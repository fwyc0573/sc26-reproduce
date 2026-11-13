# Qwen fake module and MoE work observation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Clarified that the earlier native-gradient expected-failure report ran a fake physical singleton. |
| 2026-11-13 | Verified zero-valued fake dispatch, expert outputs and gradients from the completed corrected-routing audit. |
| 2026-11-13 | Prepared actual module-layout, MoE routing/dispatch and BF16 optimizer observation for all sixteen approved logical case/ranks. |

## Purpose and limits

This is the P3 work-identity prerequisite. It observes actual inputs/outputs of leaf modules, actual routing indices/scores, dispatched expert inputs, tokens per expert, expert outputs and MoE outputs. It reuses the existing work audit, Qwen fit runner and optimizer-state fingerprints. Core simulation interfaces and trace formats remain unchanged. Transfers and hashes make this an observation workload, never a timing control or accuracy pass. Both accepted Qwen topologies are retained; each logical rank0..7 runs on one physical GPU with one warmup and one observed complete step. Formal5/10/3 work/timing validation still follows matched native capture.

## Predictions recorded before GPU execution

1. If TE internal TP collectives use the physical singleton group rather than the logical TP2 layout, fake attention projection sequence dimensions will differ from the native TP2 execution contract even when parameter shards have the expected shape. Record actual QKV/projection module inputs/outputs; do not infer correctness from config.tensor_model_parallel_size alone.
2. If metadata-only MoE exchange or row restoration changes expert work, the actual dispatched input rows/values or per-expert counts will show the change while the restored MoE output shape can still fit. Record both boundaries, not just final output.
3. If the BF16/chained-optimizer observer is now sufficient, all sixteen cases/ranks will produce complete two-step audits with actual model weights and Adam moments. Any observer failure is a prerequisite failure, not evidence that model computation failed.

## CPU command and result

`PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_work_audit_optimizer.py tests/unit_tests/profiler/test_work_audit_tensor_identity.py tests/unit_tests/profiler/test_scaling_tp_batch.py --tb=short`

Python3.12.13/Torch2.11.0+cu130:19PASSED in3.75s. An initial command used the nonexistent test_work_tensor_identity.py and exited4 without executing tests; corrected to the existing test_work_audit_tensor_identity.py. Python3.9 grammar and git diff checks pass. These tests preserve tensor/BF16/optimizer and batch semantics; actual module hooks still require GPU execution.

Dry-run:

`python3 tests/integration/megatron_fidelity/run_old_qwen_fit.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_fake_work_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_fake_work_1113a.json --ranks 0 1 2 3 4 5 6 7 --warmup-steps 1 --measured-steps 1 --audit-work --dry-run`

Actual:16commands, original case/rank/model fields,2train steps,8microbatches,traceoff,optimizer-state-fingerprints,one physical GPU. Exact dry-run `/data/ycfeng/tmp/megatron-qwen-work-audit-dry-run-1113.json`. Existing non-audit fit execution remains available through the same runner.

## GPU execution

Launcher: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-fake-work-launch-1113.py`. OneH800/codesign,16CPU/128GB,pinned company image,local isolated-worktree mount; node guard excludes the live Dense node0301. All task requests total2H800, within the accepted8GPU ceiling. Exact submission/model/terminal evidence will be recorded in old_qwen_fake_work_submission_1113a.json and old_qwen_fake_work_1113a.json. Raw data remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_fake_work_1113a/`. Result pending.

Pre-submission launcher attempt exited1 at exclusive report-file creation because the copied temporary launcher retained the previous fit submission filename. No RJob was created, and the existing fit evidence was preserved. Corrected only the new launcher report filename before submitting the prepared audit.

## Isolated TE sequence-parallel comparison

The same recorded hypothesis also has a smaller direct check: construct the repository's actual TELayerNormColumnParallelLinear QKV and TERowParallelLinear projection at the retained Qwen TP2 dimensions. Real execution uses two physical TP ranks and fake execution uses one physical rank with logicalTP2. Keep BF16, sequence parallelism, RMSNorm epsilon, head/query-group/KV widths and actual fit seed1234. Run forward only with finite synthetic inputs; PP/DP/EP and full attention/backward/optimizer are outside this isolated diagnostic. This settles the specific boundary shape question while the eight-GPU full reference remains resource-dependent.

Expected if the singleton-group hypothesis is correct: identical QKV weight shard shape1536x1024, native QKV output sequence256 versus fake128, and different projection input sequence despite both final projection outputs restoring128local rows. If output layouts agree, this hypothesis is rejected for the inspected wrapper/runtime. No TE runtime source or core behavior is changed for the probe.

Script: `tests/integration/megatron_fidelity/probe_qwen_te_sequence_parallel.py`. Dry-run with `--native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_b_commands_1113.json --case tensor_parallel --seed 1234 --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_te_sequence_parallel_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_te_sequence_parallel_1113a.json --dry-run` produces native2/fake1commands at12layers/hidden1024/sequence256/MBS1/16heads/4querygroups/KV128/FFN3072. Python3.9 grammar passes. Seed comes from the actual corrected fit's resolved_arguments, not a new model assumption.

Launcher `/data/ycfeng/tmp/megatron-qwen-te-sequence-launch-1113.py` requests2H800/16CPU/128GB/codesign,company image/local isolated mount,excludes Dense0301. With Dense1and queued audit1, total task requests4≤8. No full native reference is claimed from this allocation. Result pending.

Actual isolated TE result: exp-1113-132624-304478 completedSucceeded,modelsubprocesses/native2ranks/fake1rankallreturn0,containerexit0/restart0,on node0401 distinct from Dense0301 and audit0162. All outputs finite. QKV weights both1536x1024. NativeQKV output256x1x1536,fake128x1x1536; nativeprojection input256x1x1024,fake128x1x1024; finalprojection outputboth128x1x1024. The predicted missing sequence-parallel work is observed; this is a work-identity failure, not a full-model compute-error measurement. InstalledTEversion1.3.0+5b90b7f base.py,linear.py,layernorm_linear.py bytes exactly match the public5b90b7f sources fetched for inspection; the earlier TE anomaly-placeholder explanation now has verified installed-source identity. Exact source hashes and per-rank layouts are retained in old_qwen_te_sequence_parallel_1113a.json and submission/terminal evidence in old_qwen_te_sequence_parallel_submission_1113a.json. Fetches used bounded40second curl; web page extraction returned no readable content, so conclusions rely on the verified local source and actual probe outputs.

All-rank work observation is still running. First three expert-replica ranks have each two complete8F/8B/1finalization/1optimizersteps,552leaf-modulecalls and48MoErecords perstep, actual3optimizerparametergroups with fingerprints. This validates the observer's actual TP1 model path only; no claim for remaining ranks, TP2 or native identity yet.

## All-rank audit result

PASS for the declared functional observation only. `exp-1113-132342-831565` completed on node0162: all16case/ranks return0; each has2complete steps,8F/8B/1gradient-finalization/1successful finite optimizer update. Each step records552leaf-module calls,48MoE boundaries and3BF16 optimizer parameter groups. Creator i-fengyicheng, current-machine NFS source100.96.128.195 and pinned company image verified; platform/replicaSucceeded,exit0/restart0; launchersession84344exit0. Recorded source hashes still match406a82c. Selected evidence `old_qwen_fake_work_summary_1113a.json`; submission/terminal `old_qwen_fake_work_submission_1113a.json`. Full24,572,224-byte report is retained at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_fake_work_1113a/fit.json`, with SHA256 in the selected summary. The raw report is excluded from the commit.

First-layer dispatched token count sums are998/1050 for expert-replica EP ranks0/1;1522/526 for the TP2 EP ranks0/1. These observed count sums equal actual dispatched rows. The controlled fixed-routing profile is asymmetric; no native count identity is inferred. Each step records module layouts and actual routing/input/output fingerprints, but no matching8-GPU native audit has executed. Source is released for the planned merge. The proven TE intermediate mismatch and its isolated correction remain tracked on the TE worktree; ordinary routing, matched remote values, BF16 optimizer state,5%compute and10%step criteria remain unqualified.


## Corrected routing still executes zero-valued expert work

The retained corrected report `old_qwen_fixed_routing_fit_1113c.json` is the successful15-step rank0/rank7 audit from exp-1113-141302-026097. Its SHA256 remains `a013da26da7b6d5f46b782d70c4edb902e0c966196d82e9c6a2c4754caea1d25`, identical to the archived cloud receipt. The raw22MB local file remains untracked because the native continuation reads its completion flags. It must be retained while that launcher is waiting.

Exact inspection command: `PYTHONDONTWRITEBYTECODE=1 python3 tests/integration/megatron_fidelity/inspect_qwen_work_values.py --capture task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_fixed_routing_fit_1113c.json --output /data/ycfeng/tmp/megatron-qwen-fake-values-1113a.json`. CPU Python3.10.6; no GPU or cloud scan. Selected output `old_qwen_fake_values_1113a.json` retains the immutable capture identity, query identity and every step's counts. The query computes the canonical zero digest for each observed BF16/FP32 layout and compares it with the auditor's numeric-zero-normalized SHA256. Signed zero is therefore treated as zero; the original raw fingerprint remains available in the audit.

| Observed quantity | Rank0, all15steps | Rank7, all15steps |
| --- | ---: | ---: |
| MoE calls with nonzero input identities | 720/720 | 720/720 |
| Dispatched input identities matching zero | 720/720 | 720/720 |
| Expert output identities matching zero | 720/720 | 720/720 |
| MoE output identities matching zero | 720/720 | 720/720 |
| Expert gradients before optimizer matching zero | 180/180 | 180/180 |
| Successful finite optimizer steps | 15/15 | 15/15 |

Each measured step also has48/48zero dispatched inputs/outputs and12/12zero expert gradients. All15steps include5warmup and10measuredsteps. Dispatched layouts remain996x1024/1052x1024 BF16, matching the corrected routing workloads. Total1440observed nonzero MoE inputs become zero dispatched inputs; all360expert gradient identities are zero. Assertions for all ranks/steps/counts, unchanged capture SHA256 and successful optimizer updates PASS. Independent CPU comparison against the actual `tensor_identity` implementation accepts positive/negative zero and rejects a tensor of ones for both observed dtypes. Python3.9AST anddiffchecksPASS. No measurement or behavior change was made by this query.

Observed code cause: `megatron/core/tensor_parallel/mappings.py::_profiled_all_to_all_single` returns `input_.new_zeros` when fake variable-split exchange has `output_split_sizes`. `MoEAlltoAllTokenDispatcher.token_permutation` feeds this output through local permutation and optional TP gather to the experts; `token_unpermutation` uses the same exchange for returning expert results. Thus a successful full fake optimizer step does not establish matched expert values, gradients or state. This is separate from the fixed-generator row-count correction.

Limits: this is actual fake-value evidence only. Native per-layer values remain pending; no native/fake numerical difference or timing impact has been measured here. Zero-valued tensors can still execute GEMM kernels of the recorded shapes, so zero gradients alone do not quantify compute-time bias. The already-prepared native audit will retain the corresponding forward and backward boundary values before any correction or timing acceptance is claimed.


## Earlier autograd diagnosis is not a distributed native reference

The retained `old_qwen_tp2_rank7_native_gradients_1113a.json` is explicitly an expected-failure autograd diagnosis. Its actual command uses`--nproc-per-node 1`, `--is-scaling-mode`, `--fake-world-size 8` and`--fake-current-rank-id 7`. The filename's native-gradient wording describes the autograd diagnostic choice, not real eight-rank execution. It cannot supply the missing matched native MoE values, gradients or state. The planned two-case eight-H800 native audit remains the source for that evidence.
