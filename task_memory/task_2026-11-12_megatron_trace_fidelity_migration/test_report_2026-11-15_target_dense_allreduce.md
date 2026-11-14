# Target Dense Communication Profile Validation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded complete target-runtime measurements, independent verification, terminal release and unchanged profile decision. |

The existing analytical profile passes all three actual target Dense payloads. The observed errors are at most 0.755726%, below the diagnostic 5% criterion. No profile values were changed by this experiment. This completes the communication prerequisite for these direct two-member FP16 SUM operations; compute, whole-step scheduling, coalesced arrival and overlap acceptance remain pending.

The payloads are taken from the complete qualified target native inputs. Each is 1,048,576 bytes smaller than its old-version counterpart. The target uses NCCL 2.28.9, while the original measured profile used NCCL 2.18.6. This experiment tests profile applicability against the changed runtime and actual payloads without fitting to the new outputs.

| Payload bytes | Predicted ms | Actual ms | Absolute error ms | Relative error | Result |
| --- | --- | --- | --- | --- | --- |
| 6880362496 | 42.23 | 42.323215485 | 0.093215485 | 0.220246698% | PASS |
| 6863601664 | 42.10 | 42.017135620 | 0.082864380 | 0.197215680% | PASS |
| 419430400 | 2.70 | 2.720559955 | 0.020559955 | 0.755725108% | PASS |

Actual duration is the median of the three repetition medians. Each repetition median uses the ten measured-step maxima across both ranks. All 270 rank samples, including 180 measured samples, are retained. All endpoint checks equal 3.0, durations are finite and positive, and each rank completed 3 repetitions of 5 warmup plus 10 measured iterations. The two selected GPUs share the observed NV8 connection. Repetition values and individual samples are in `target_dense_allreduce_measurements_1115jf.json`.

Exact submission command:

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-allreduce-launch-1115jf.py
```

The unchanged workload is `tests/integration/megatron_fidelity/measure_dense_allreduce.py`. Worker `/data/ycfeng/tmp/megatron-target-allreduce-worker-1115jf.py` invokes `/data/ycfeng/envs/megatron-core020-cu130/bin/python -m torch.distributed.run --standalone --nproc-per-node 2` with the cases file, `--warmup-steps 5 --measured-steps 10 --repetitions 3`. The complete argument vector is retained in `target_dense_allreduce_business_1115jf.json`. CPU preparation is recorded in `target_dense_allreduce_preflight_1115jf.json`; independent output verification ran `/data/ycfeng/tmp/megatron-verify-target-allreduce-1115jj.py` and exited 0.

Runtime: Python 3.12.13, Torch 2.11.0+cu130, CUDA 13.0, NCCL 2.28.9; native target environment also contains TE 2.20.2. No conda activation. Submission uses the personal Python RJobBackend, H800/codesign, two GPUs, eight CPUs and 64GB in one replica. Job `exp-1115-073822-761782` ran on node gpu-h800-0457 and completed Succeeded, container exit 0, restart 0; launcher 3457 exited 0 and is absent. Independent evidence checks creator i-fengyicheng, company image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4, local NFS 100.96.128.195:/data/ycfeng:/data/ycfeng and all four frozen source hashes. The benchmark's source freeze is released. No repeated GPU measurement is needed.

Canonical cloud output: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_allreduce_1115jf/`. `business.log`, two rank reports and full samples remain there. Independent verification checks cloud/local JSON and byte identities. Measurements SHA256: a60aa3d68079f499aa662c3d5020f60f1b4439d81a06333af6a878ecdcd81db2. Business SHA256: 98865e39c04f57be35c13481a32a07414a66afbaea6c3f34c9ecba92c7f38e92. Evidence: `target_dense_allreduce_verified_1115jj.json`, `target_dense_allreduce_profile_1115ji.json`, `target_dense_allreduce_platform_1115jg.json` and the submission receipt.

The latest independent read 1115jl keeps old Dense launcher 4294 and target strict fake launcher 57413 Running, on separate nodes. Their 2,029 unique source hashes remain unchanged and their aggregate allocation is two H800 GPUs. Read 1115jm observes Dense rank2 12/12 commands and 6/6 exports; rank3 7/12 commands and 3/6 exports. Strict fake has one completed iteration with finite grad norm 27.578, skip 0 and NaN 0, but no final business verdict. These observations do not qualify fifteen-step strict equality or timing acceptance. Keep both launchers alive; consume complete results before the prepared eight-GPU Qwen native run.
