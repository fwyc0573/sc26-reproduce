# Matched Qwen Deterministic Backward Work Audit

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded successful two-step native work, terminal verification, and CPU command qualification for the strict fake continuation. |

## Scope and expectations

This P4 experiment tests the observed variation in default expert backward accumulation. It keeps deterministic algorithms disabled during forward and enables them only inside each actual backward call. Native and fake must use the same setting. Expected native work: expert-replicas topology, eight ranks, two complete steps, eight forward and eight backward calls per rank/step, one finalization and one successful optimizer update per rank/step. This is a causal work prerequisite; it does not satisfy the formal five-warmup/ten-measured/three-repetition timing protocol.

## Native execution and verification

Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-deterministic-backward-launch-1113t.py`. The exact worker command is retained in `qwen_native_deterministic_backward_submission_1113t.json` and the business report. It runs `tests/integration/megatron_fidelity/run_old_qwen_native_work.py --cases expert_replicas --warmup-steps 1 --measured-steps 1 --deterministic-backward` with the retained native command manifest.

- Job: `exp-1113-213051-270158`; source commit: `77002d43569ecaae52bdc7ea1e20204c70b22e4f`.
- Resources: eight H800 GPUs, 64 CPU, 256 GB, codesign, one replica; creator `i-fengyicheng`.
- Company image: `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`.
- Local NFS: `100.96.128.195:/data/ycfeng:/data/ycfeng`. Actual node: `gpu-h800-0571.host.platform.shaipower.com`.
- Interpreter: `/opt/conda/envs/megatron_env/bin/python`, Python3.9.18, as reported by the business runner. Worker `nvidia-smi -L` records eight NVIDIA H800 devices.
- Environment: `CUDA_DEVICE_MAX_CONNECTIONS=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`; the launcher also retains its recorded metacache setting.
- Platform and replica Succeeded; nonempty container status shows exit0, restart0, start13:39:30Z, finish13:40:54Z. Launcher28344 exited0. A subsequent personal API read confirmed creator, local mount and actual imageID.
- All12 frozen source/input hashes match. The freeze was released only after the owner terminal receipt, successful business report and actual terminated container were available.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Complete rank-steps | 8×2=16 | 16 | PASS |
| Forward/backward calls per rank-step | 8/8 | 8/8 on all16 | PASS |
| Finalization/optimizer calls per rank-step | 1/1 | 1/1 on all16 | PASS |
| Optimizer successful and finite norm | All16 | All16 | PASS |
| Native MoE boundary records | 48 per rank-step | 48 on all16; total768 | PASS |
| Actual deterministic backward modes | Eight true values per rank-step | Native runner checks each retained raw audit | PASS, independently rechecked by the operand preparation |
| Business completion | Complete eight-rank report | `execution_completed=true`, one case, all8 ranks | PASS |

Artifacts: `qwen_native_deterministic_backward_1113t.json` and its submission receipt. Large native tensors and raw audits remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_native_deterministic_backward_1113t`.

A Starting-phase read first lacked container status and later encountered a temporarily unfilled imageID. These were read-script failures, not native workload failures. The final verification requires nonempty terminated statuses and the exact actual image; it never treats an empty list as a successful container exit.

## Strict fake command preparation

The existing `tests/integration/megatron_fidelity/run_qwen_expert_receive_probe.py` now reads the completed native work report rather than assuming a15-step scheduler. It binds pipeline readiness to that report, requires all native raw audits to belong to the chosen directory, retains strict expert send/receive equality, copies the backward mode from the native report and checks the actual fake modes. A rank selection permits one-H800 rank0 diagnosis while preserving the existing all-rank workflow; physical device assignment follows the selected command order, including logical rank7 on one GPU.

CPU command preflight:

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-deterministic-fake-preflight-1113v.py
```

Python3.10.6; six checks PASS: rank0 has matching two-step train/decay settings, trace-start1 and one actual replay step; logical rank7 builds one command; default selection retains all8 ranks; duplicate/out-of-range ranks are refused; native default mode omits the deterministic flag; stale pipeline readiness is refused. These checks use explicitly synthetic command fixtures without GPU or business execution. `git diff --check` PASS. Actual fake gradients, complete propagation, DP reductions, optimizer state and timing remain unverified.

## Operand preparation and remaining acceptance

The next CPU-only job uses `/data/ycfeng/tmp/megatron-qwen-deterministic-prepare-launch-1113u.py` and `/data/ycfeng/tmp/megatron-qwen-deterministic-prepare-1113u.py`. Its launcher dry-run passed after native terminal/hash/freeze checks. Expected outputs are128 validated pipeline tensors and384 validated step0 expert boundaries. Actual CPU readiness and the one-H800 strict fake comparison will be appended after their results exist.

No compute or simulated-step prediction is available for this matched pair yet. Absolute and relative timing errors are therefore pending, not PASS. Exact equality, complete DP/TP/optimizer state, the formal5%compute/10%step protocol, profiler perturbation, overlap, fixed-target migration, B full fake, A and final skills remain required.
