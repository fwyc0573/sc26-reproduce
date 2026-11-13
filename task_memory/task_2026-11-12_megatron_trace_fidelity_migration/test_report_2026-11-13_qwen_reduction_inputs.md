# Qwen Native Reduction Input Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Clarified actualNCCL2.18.6 and genericLL-entry dispatch; executed protocol remains a mask-tested hypothesis. |
| 2026-11-13 | Recorded complete payload and group validation, exact two-member reconstruction and the failed four-member arithmetic hypotheses. |

## Execution and acceptance

Local launcher: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-reduction-inputs-launch-1113y.py`. Consumer: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-consume-reduction-inputs-1113y.py`. Exact worker command:

```text
/opt/conda/envs/megatron_env/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/tests/integration/megatron_fidelity/inspect_qwen_reduction_inputs.py --native-work-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_native_reduction_work_1113w.json --output /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_reduction_inputs_ready_1113y.json --threads 8
```

Job `exp-1113-221254-336882`: zero GPUs, eight CPUs, 32GB, codesign, creator `i-fengyicheng`. Python3.9.18/Torch2.1.2 in the fixed company image; current local NFS verified. Node `gpu-h800-0285.host.platform.shaipower.com`; container ran14:17:07Z–14:20:04Z on November13,2026. Succeeded, containerexit0/restart0 and launcher78907exit0. All five frozen source/input hashes match and the freeze is released. Submission and terminal evidence: `qwen_reduction_inputs_submission_1113y.json`.

CPU preflight used Python3.10.6/Torch2.1.0+cu121 in `/data/ycfeng/tmp/megatron-fidelity-cpu-venv`: imported the inspector and evaluated all15 distinct four-input binary addition trees on `[1,2,3,4]` and twice those values. All15 returned exactly `[10,20]`; CLI `--help` passed. Actual qualification uses the company runtime and native inputs, not those synthetic values.

## Observed results

Expected64 native payloads from8ranks ×2steps ×4collectives and complete peers for every group. Actual **PASS**:64 payloads,28 groups,14,920,153,856 bytes. Every manifest/payload rank, step, ordinal, operation, membership, input identity, tensor shape/dtype and finiteness check passed. All peers report the same native reduced-output identity. Results: `qwen_reduction_inputs_ready_1113y.json`.

The existing `DenseReductionReplay` reconstructed every two-member group using the actual local input and the other member's original input. All24 groups and both members of each group **PASS exact**. These cover expert-replica gradients and both optimizer model-parallel scalar reductions over both steps.

For each four-member denseDP reduction, the inspector tested12 distinct left-associated binary trees and three balanced trees against the native output fingerprint. All four group/step reductions **FAIL exact reconstruction** for every candidate. The actual groups are `[0,1,2,3]` and `[4,5,6,7]` in each step. This disproves a single whole-buffer binary addition tree for these captured outputs. It does not identify the full NCCL arithmetic schedule. Native output tensors are absent, so elementwise absolute/relative errors and matching chunk boundaries are unavailable. No tolerance was changed.

Independent group verification **PASS**: a bounded read of all16 native manifests through the authorized personal cloud mount, followed by `sim_initialize_model_parallel(world_size=8, tensor_model_parallel_size=1, pipeline_model_parallel_size=2, context_parallel_size=1, expert_model_parallel_size=2)` on the local CPU, confirms all64 memberships against the existing fake group generator. Selected evidence and source hash: `qwen_reduction_group_identity_1113y.json`. Script `/data/ycfeng/tmp/megatron-qwen-reduction-members-1113y.py`; exact cloud source `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_native_reduction_inputs_1113w/collectives/expert_replicas`.

A bounded read of the existing `expert_replicas_repetition0_nvtx.sqlite` shows native `ncclKernel_AllReduce_RING_LL_Sum_float` kernels. Candidate upstream v2.18.1-1 source inspection shows ring reductions indexed by chunks; the installed NCCL version and actual launch parameters still need verification. The current evidence supports capturing actual reduced tensors to diagnose those chunks. It does not permit selecting an arbitrary sum order or copying native reduced tensors into fake results.

## Limits and next check

All native inputs and logical memberships qualify; two-member arithmetic qualifies. Four-member reconstruction, fake post-DP/optimizer state and later nonzero-LR steps remain unqualified. The next bounded native capture must retain reduced tensors as a diagnostic oracle and runtime reduction information. Its tensors are compared with results computed from local/peer inputs; they are never the replay result. Formal5% compute/10% simulated-step accuracy, profiler perturbation, migration, B/A and final skills remain unfinished.


## Later Runtime and Kernel-Entry Clarification

The completed native output capture1113z and independent fixed-imageCPUquery1113ac establish installedNCCL2.18.6, not the earlier2.18.1 candidate. Official2.18.6 `common.h` generates LL-named inline entry kernels but dispatches nonmatching work.funcIndex through ncclFuncs. Therefore the retained `_RING_LL_` kernel name is not proof of the executed protocol. Subsequent source-derived LL and SIMPLE chunk hypotheses must pass actual output masks; see `test_report_2026-11-13_qwen_reduction_outputs.md` and `qwen_nccl_ring_source_1113ae.json`. Original64input qualification, DP2exact and globalDP4tree-failure observations are unchanged.
