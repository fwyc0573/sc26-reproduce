# 1. Assignment and outcome

**Outcome: implemented.** The assigned launcher corrections, matrix regeneration, and required checks are complete. Final acceptance remains with Claude.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`.

Authorized project writes were the four formal Dense matrix scripts, `tests/unit_tests/profiler/test_target_dense_timing_matrix.py`, and `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_timing_plan_20261119formal.json`. Only two matrix scripts, the test file, and the formal JSON changed. Private verification scripts, baselines, caches, and outputs reside under `/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef`.

Read the existing launcher, matrix helpers, worker, release checker, relevant tests, requirements, plan, progress, installed StepMind serialization code, and the released dq wrapper. The previous implementation report was available through its executor’s `response-1.json`; its named `implementation.md` was not present at that scratch location. No applicable AGENTS.md or CLAUDE.md files were found.

Preserved the settled protocol, thresholds, command counts, mode roles, readiness treatment, one-rank-per-launcher design, eight-GPU ceiling, unbound-job refusal, worker excluded-node refusal, and source/readability checks. Applied the lead’s explicit decisions: HTTP 404 means absent; node isolation uses a temporary `Task.to_k8s_template` wrapper rather than `ResourceConfig.node_selectors`.

No historical receipt, task record, simulator file, frozen capture/analysis source, Git state, dependency, or platform state was modified. No delegation, submission, stop, GPU execution, or other platform write occurred.

# 2. Changes

All four changed project files existed before this assignment as the prior executor’s work. No new project file was introduced.

- `tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py::account_gpus`: `account_gpus` classifies an exception with status 404 as absent, inactive, and node-free, including when disappearance occurs during the replica query. Absent entries retain the receipt’s historical allocation for duplicate/conflict validation but contribute zero to the active GPU sum. Their names are deduplicated and sorted under `absent_jobs`. Other query errors retain unknown aggregate accounting and refuse admission.
- `tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py::excluded_node_templates`: adds `excluded_node_templates`, a scoped context manager that appends `metadata.name` / `NotIn` to `matchFields` in every existing required node-selector term. Existing expressions and fields remain intact. With no exclusions, it does not replace the method or alter the template. `finally` restores the original method, including exceptional exits.
- `tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py::exclusions_serialized`: replaces the discarded-selector probe with `exclusions_serialized`, checking every required term for every excluded node. The launcher independently verifies H800 from the serialized task’s actual `positiveTags`, rather than reporting a hard-coded successful tag check. Installed RJob serialization represents H800 in taskSpec `positiveTags`; mocked existing H800 matchExpressions are also verified unchanged.
- `tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py::main`: removes the `node_selectors` configuration path and probe. Applies the wrapper during both preflight serialization and future `spawn_tasks` serialization, restoring it afterwards. Dry-run output and future receipts record `absent_jobs`, excluded nodes, and `node_exclusion_check`.
- `tests/integration/megatron_fidelity/target_dense_timing_matrix.py::prepare_matrix`: updates generated `submission_rules` to describe HTTP-404 absent accounting and the actual temporary Task-template matchFields mechanism.
- `tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_absent_jobs_count_zero_but_other_query_errors_refuse`: updates the existing 46 cases without changing their total. Covers 404 on either query stage, zero counted GPUs, absent-job listing/deduplication, historical receipt immutability, and continued refusal for 403 and timeout errors.
- `tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_launcher_wraps_templates_preserves_h800_and_records_absent_jobs`: replaces selector-backend mocks with Task-template serialization mocks. Checks dry-run never submits, exclusions survive serialization, missing H800 refuses, the original method is restored, and a fully mocked submission records absent jobs and excluded nodes while using the wrapper during spawn.
- `tests/unit_tests/profiler/test_target_dense_timing_matrix.py::test_template_exclusions_preserve_every_term_and_restore_original`: checks every-term exclusions, preservation of existing H800 expressions and matchFields, unchanged templates without exclusions, normal/exceptional restoration, and refusal when a term or excluded-node value is missing.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_timing_plan_20261119formal.json:28`: regenerates rules and source hashes. Only the launcher and matrix-helper hashes differ from the previous matrix; all 48 commands, protocol values, and formal simulator input paths remain identical.
- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_timing_plan_20261119formal.json:4296`: replaces the blocked preflight with the successful real rank-0 snapshot, including the complete parsed dry-run output and exact stdout/stderr paths and hashes. Status remains `prepared_not_submitted`; `submitted` remains false.

Private scratch scripts introduced for reproducible verification: `refresh_formal_matrix.py`, `real_rjob_node_exclusion.py`, and `verify_final_matrix.py`, all under the scratch root above. Matrix regeneration uses `prepare_matrix` and applies the generated changes through `apply_patch`.

No deviation from the lead’s agreed behavior or authorization was necessary.

# 3. Verification

## CPU regressions — PASS

Working directory was the project root. Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python **3.12.13**. Environment:

```sh
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/tmp
export TORCHINDUCTOR_CACHE_DIR=/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/torchinductor
export SIMULATOR_HARDWARE_TYPE=H800_SXM
```

Exact test commands:

```sh
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_target_dense_timing_matrix.py --basetemp=/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/pytest/46-new

/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py --basetemp=/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/pytest/41-set

/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider megatron-sim-engine/tests/unit/test_simu_engine_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_pipeline_batch_compute.py megatron-sim-engine/tests/unit/test_simu_engine_cc_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_ep_exp_semantics.py megatron-sim-engine/tests/unit/test_simu_engine_gradient_finalize_compute.py megatron-sim-engine/tests/unit/test_simu_engine_tp_finalization_compute.py tests/unit_tests/performance/test_cmd_subop_compute_timestamps.py tests/unit_tests/profiler/test_core020_backward_provenance.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py tests/unit_tests/profiler/test_native_compute_scopes.py tests/unit_tests/profiler/test_native_cmd_activity.py tests/unit_tests/profiler/test_native_event_activity.py tests/unit_tests/profiler/test_target_dense_timing_matrix.py --basetemp=/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/pytest/143-final
```

Expected and observed results:

| Check | Observed | Result |
| --- | --- | --- |
| Updated matrix regressions | 46 passed in 0.37s | PASS |
| Required simulator/performance set | 41 passed in 2.27s | PASS |
| Combined selection before final snapshot refresh, same files with basetemp `143-combined` | 143 passed in 2.69s | PASS |
| Combined selection after final snapshot refresh | 143 passed in 2.83s | PASS |

Resolved tooling failures: the initial 46-case invocation encountered 21 fixture setup errors because the scratch `pytest` parent directory did not exist; 25 cases passed. Creating that authorized scratch parent allowed the identical command to pass all 46 cases. The first matrix-refresh helper invocation was rejected by `apply_patch` because its generated hunks retained unified-diff numeric headers; normalizing those headers to `@@` fixed the helper, and both subsequent refreshes succeeded. Neither failure required a product-code correction.

## Matrix, source freeze, and worker guard — PASS

Executed:

```sh
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/refresh_formal_matrix.py
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/refresh_formal_matrix.py --preflight
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/verify_final_matrix.py
sha256sum -c /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/baseline/frozen_sha256.txt
```

Observed: 1,678 current source hashes match; 48 commands validate; commands, protocol, and formal input paths are unchanged; only the two corrected source hashes changed; the preflight’s parsed output equals the exact saved stdout; stdout/stderr hashes match; all worker-bound sources and the matrix are world-readable/traversable. Changed Python files parse and have no trailing whitespace.

The scratch verifier also invokes the unchanged worker with a mocked excluded worker node. It exits 1 with `Worker scheduled on an excluded task node`, leaves all twelve commands NOT_RUN, and reaches no GPU command.

All eleven explicitly baselined frozen/unchanged files pass SHA256 verification: the two profiler sources, three dm-bound analysis files, four frozen integration capture/probe/fake-work files, and the existing matrix worker and release checker.

## Real StepMind checks — PASS, read-only

Interpreter resolved to `/data/ycfeng/tmp/stepmind-env/bin/python`, Python **3.10.6**. Both commands ran from `/data/ycfeng` after the required environment setup:

```sh
export KUBEBRAIN_WORKSPACE_NAME=ws-7fb014dfb4e3d7fe KUBEBRAIN_NAMESPACE=shai-core KUBEBRAIN_CLUSTER_ENTRY=https://platform.shaipower.com
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/tmp
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export STEPMIND_BACKEND=rjob
"$STEPMIND_PYTHON" -B /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/real_rjob_node_exclusion.py > /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/real_rjob_node_exclusion.stdout 2> /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/real_rjob_node_exclusion.stderr
"$STEPMIND_PYTHON" -B /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py --rank 0 --dry-run > /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/dense_rank0_dry_run.stdout 2> /data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/dense_rank0_dry_run.stderr
```

Both exit **0**. The real dry-run observed **0 active task GPUs + 1 requested = 1**, below the eight-GPU ceiling. It queried 33 receipt-owned job names, classified 30 as absent, and had zero unresolved jobs and zero blockers. No live task GPU node required exclusion at that instant, so the real dry-run affinity remains unchanged as `{}`. The required fallback CPU check with the real RJob class demonstrates a sample exclusion and H800 retention without submission:

```json
{
  "cpu_only": true,
  "job_created": false,
  "positive_tags": [
    "H800"
  ],
  "excluded_nodes": [
    "dense-timing-sample-excluded-node"
  ],
  "affinity": {
    "nodeAffinity": {
      "requiredDuringSchedulingIgnoredDuringExecution": {
        "nodeSelectorTerms": [
          {
            "matchFields": [
              {
                "key": "metadata.name",
                "operator": "NotIn",
                "values": [
                  "dense-timing-sample-excluded-node"
                ]
              }
            ]
          }
        ]
      }
    }
  },
  "no_exclusions_affinity": {},
  "original_method_restored": true
}
```

The refreshed preflight is timestamped `2026-11-19T11:32:44.289736+00:00` (November 19, 2026, 19:32:44 Hong Kong time).

## Exact rank-0 dry-run stdout

Retained at `/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/dense_rank0_dry_run.stdout`, 14,813 bytes, SHA256 `691baea71cef449851d3cdd63a65226d178b468d399df043e044168ceccaaf4a`. The complete parsed output is also embedded in the formal matrix’s `submission_preflight.dry_run_output`.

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
  "excluded_nodes": [],
  "absent_jobs": [
    "exp-1112-191356-660772",
    "exp-1112-192445-539525",
    "exp-1112-193954-713351",
    "exp-1112-194701-226668",
    "exp-1112-195840-687430",
    "exp-1112-200544-974918",
    "exp-1112-200939-008355",
    "exp-1112-201951-282928",
    "exp-1112-203202-589310",
    "exp-1112-203336-451018",
    "exp-1112-205901-316857",
    "exp-1112-210017-855427",
    "exp-1112-211529-053082",
    "exp-1112-211837-709477",
    "exp-1112-212345-058213",
    "exp-1112-213218-624360",
    "exp-1112-214608-486217",
    "exp-1112-214723-250070",
    "exp-1112-215429-462576",
    "exp-1112-221217-950958",
    "exp-1112-222228-752127",
    "exp-1112-224742-549175",
    "exp-1112-230128-180401",
    "exp-1113-001906-468817",
    "exp-1113-003119-326045",
    "exp-1113-125007-491543",
    "exp-1113-133727-836985",
    "exp-1113-140114-427555",
    "exp-1113-162740-083100",
    "exp-1113-233310-179776"
  ],
  "affinity": {},
  "node_exclusion_check": {
    "mechanism": "Task.to_k8s_template matchFields metadata.name NotIn in every required nodeSelectorTerm",
    "excluded_nodes_enforced": true,
    "h800_required": true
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
    "aggregate_task_gpu": 1,
    "gpu_limit": 8,
    "excluded_nodes": [],
    "absent_jobs": [
      "exp-1112-191356-660772",
      "exp-1112-192445-539525",
      "exp-1112-193954-713351",
      "exp-1112-194701-226668",
      "exp-1112-195840-687430",
      "exp-1112-200544-974918",
      "exp-1112-200939-008355",
      "exp-1112-201951-282928",
      "exp-1112-203202-589310",
      "exp-1112-203336-451018",
      "exp-1112-205901-316857",
      "exp-1112-210017-855427",
      "exp-1112-211529-053082",
      "exp-1112-211837-709477",
      "exp-1112-212345-058213",
      "exp-1112-213218-624360",
      "exp-1112-214608-486217",
      "exp-1112-214723-250070",
      "exp-1112-215429-462576",
      "exp-1112-221217-950958",
      "exp-1112-222228-752127",
      "exp-1112-224742-549175",
      "exp-1112-230128-180401",
      "exp-1113-001906-468817",
      "exp-1113-003119-326045",
      "exp-1113-125007-491543",
      "exp-1113-133727-836985",
      "exp-1113-140114-427555",
      "exp-1113-162740-083100",
      "exp-1113-233310-179776"
    ],
    "blockers": [],
    "ignored_malformed_nonreceipt_json": [
      "dense_allreduce_profile_red_1115in.json"
    ],
    "queried_job_count": 33,
    "unresolved_job_count": 0
  }
}
```

Exact dry-run stderr is retained at `/data/ycfeng/tmp/codex-implement/339e008f-5e3a-407f-853f-0e61b69106ef/dense_rank0_dry_run.stderr`, SHA256 `32b7b239f13a7d67e79f178213f84f6c01c0d0b22c09403194f81b4c8990fbf6`:

```text
/data/ycfeng/tmp/stepmind-env/lib/python3.10/site-packages/paramiko/pkey.py:82: CryptographyDeprecationWarning: TripleDES has been moved to cryptography.hazmat.decrepit.ciphers.algorithms.TripleDES and will be removed from cryptography.hazmat.primitives.ciphers.algorithms in 48.0.0.
  "cipher": algorithms.TripleDES,
/data/ycfeng/tmp/stepmind-env/lib/python3.10/site-packages/paramiko/transport.py:253: CryptographyDeprecationWarning: TripleDES has been moved to cryptography.hazmat.primitives.ciphers.algorithms.TripleDES and will be removed from cryptography.hazmat.primitives.ciphers.algorithms in 48.0.0.
  "class": algorithms.TripleDES,
2026-11-19 19:31:59.382 | INFO     | steptron.exp.base_exp:find_leaf_task_specs:4512 - Get TaskSpecs from entire config tree:
- @ResourceConfig: default
```

These deprecation warnings do not affect the successful checks. No credentials were printed.

# 4. Remaining work and decisions for Claude

- No unresolved assigned blocker or new authorization decision remains.
- The successful admission result is a point-in-time observation, not a reservation. Rerun the real dry-run immediately before any operator submission; a newly unbound GPU job or non-404 query failure must still refuse.
- Actual submission, scheduler placement, twelve-command GPU execution, monitoring, release, and formal accuracy comparison are NOT_RUN and remain Claude-owned. The real-RJob CPU check proves serialization, not new live scheduler placement.
- No formal timing accuracy, Q6 acceptance, or migration completion is claimed.

# 5. Review handoff

Inspect the four-file diff, especially 404 handling at both query stages; wrapper application during preflight and spawn; every-term exclusion checking; serialized H800 verification; restoration on exit; and absent-job receipt fields. Confirm the formal JSON keeps all commands/protocol values unchanged and contains the successful preflight with matching source hashes.

Rerun the 46-case file, required 41-test set, combined 143-test selection, and real rank-0 dry-run as appropriate for acceptance. The private real-RJob serialization and final-matrix verification scripts are retained for reproducing the supplemental checks. Worker/release scripts and all explicitly frozen files remain unchanged.
