# Native Qwen Permutation Backward Repeatability

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded the actual one-H800 native-operand repeatability experiment. |

The same production permutation backward on identical native BF16 operands produces numerical variation in the default mode. Deterministic mode repeated results are exact. This is evidence about one gradient accumulation boundary, not full-model correctness or compute timing.

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-permutation-cpu-preflight-1113l.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-permutation-launch-1113l.py --dry-run
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-permutation-launch-1113l.py
```

The CPU preflight executes actual moe_utils.py permute via AST, with3x4BF16 tokens/3x2indices/6x4BF16 backward operands, three repeats per mode, and exact manually accumulated expected gradients. Both modes PASS. CPU Python3.10.6/Torch2.1.0+cu121. The submitted command is preserved completely in qwen_permutation_backward_submission_1113l.json; worker entrypoint is tests/integration/megatron_fidelity/probe_qwen_permutation_backward.py.

Worker exp-1113-203046-323769:1H800/8CPU/32GB,codesign,creator i-fengyicheng,node0346,company image b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4,local NFS100.96.128.195:/data/ycfeng:/data/ycfeng. Python3.9.18,Torch2.1.2,CUDA12.1. Source3c9372e. Platform/replicaSucceeded,exit0,restart0; launcher95625exit0. All6 source/input hashes unchanged before release. Container ran12:31:43–12:31:55UTC. The previous EP GPU container is ended before submission; this job occupied only1GPU.

Inputs: actual native rank0/layer5/microbatch0/step0, EP members[0,1],256x1024BF16 input,1024x1024BF16 gradient after the exact native backward_dispatch receive,topk4. Existing CPU readiness covers all384native boundaries/1152exact assembly checks. Production function source hash21b63dfc20080c1aa35845c76acb6eb339e4326763c7525e21955863d69cdb7f. No model execution, source change, equality relaxation or timer adjustment.

| Check | Expected evidence | Actual | Verdict |
| --- | --- | --- | --- |
| Default repeated backward | Variation supports duplicate-index accumulation hypothesis |20repeats not all exact; at most8919/262144elements differ, max2.9802322387695312e-08 | PASS for observed variability |
| Deterministic repeated backward | All repeats exact if this boundary causes repeat differences |20repeats exact; all element/max differences0 | PASS |
| First default versus first deterministic | Record algorithm-result difference |1843elements differ,max2.9802322387695312e-08 | Observed |
| Full-model layer4 refusal explanation | Requires actual prior-boundary gradient comparison |Not measured; prior max3.814697265625e-06 is larger | UNVERIFIED |

Differences are tensor gradient values, not milliseconds. No compute prediction/reference or relative timing error is available. The primitive evidence does not by itself prove that all full-model residuals are expected variability. Keep strict sends and inspect the actual last completed MoE backward boundary before proposing any qualification change.

Full output: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_permutation_backward_1113l/permutation_backward.json. Selected local evidence: qwen_permutation_backward_1113l.json and its submission receipt. Original EP failures remain unchanged.
