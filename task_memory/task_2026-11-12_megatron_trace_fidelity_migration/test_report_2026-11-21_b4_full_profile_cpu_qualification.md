# B.4 Full-Profile CPU Admission

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-21 | Recorded the pinned-target CPU admission result and the incomplete 60-second resume rerun. |

## Result

The retained CPU qualification passes argument, model-config, runtime-service, and training-entry admission for all 40 configured representatives: 8 GPT-175B ranks and 32 Qwen3-A30B ranks. It verifies the requested one-training-iteration, no-evaluation, mock-data, fake-process-group, and `--overlap-grad-reduce` settings against the pinned target.

This is not a full-model functional pass. The qualification does not instantiate the model, call `pretrain()`, or execute a forward, backward, optimizer, pipeline, communication, capture, simulator, or timing path. No CUDA device was visible to the CPU probe.

## Source and Runtime

- Target source: `/data/ycfeng/tmp/megatron-target-685fb8b`
- Target release and commit: `core_v0.20.0`, `685fb8bd970185e9ac3283fe32a5d6667bf4b268`
- Configuration: `full_model_target_configuration_20261118w.json`
- Configuration SHA256: `8b61dcb862fd5753f344e810fe65e57f210244b7af19857c6e16f705691f3672`
- CPU interpreter: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`
- Python: `3.12.13`
- Torch: `2.11.0+cu130`
- Visible CUDA devices: `0`
- Device capability: CPU fixture set to `(9, 0)` for H800 argument validation

The retained result also records five pinned target source hashes, all unchanged during the successful admission run, and confirms that `pretrain`, `setup_model_and_optimizer`, and `train_step` are callable. Callable availability does not prove that these paths execute successfully.

## Acceptance and Observed Values

| Case | Expected ranks | Observed | Required flags | Result |
| --- | ---: | ---: | --- | --- |
| GPT-175B | 8: `0,128,256,384,512,640,768,896` | 8 parsed; topology and model dimensions matched the saved profile | `train_iters=1`, `eval_iters=0`, mock data, fake process group, overlap-grad-reduce | PASS |
| Qwen3-A30B | 32: `0,8,...,248` | 32 parsed; topology and model dimensions matched the saved profile | `train_iters=1`, `eval_iters=0`, mock data, fake process group, overlap-grad-reduce | PASS |
| Combined | 40 | `execution_completed=true`, `passed=true` | All representative ranks admitted | PASS |

Expected acceptance was all ranks admitted with the pinned topology, model fields, batch/microbatch values, and required run flags. The saved artifact reports `all_ranks_passed=true` for both cases. No predicted/actual time comparison applies to this CPU admission check.

## Commands and Evidence

The successful task-local artifact is `target_full_profile_cpu_qualification_20261121.json`. Its inputs and output path are retained; its original shell line was not copied into the JSON. The following command reproduces the same admission check with a fresh output path:

```bash
env SIMULATOR_HARDWARE_TYPE=H800_SXM CUDA_VISIBLE_DEVICES= \
PYTHONPATH=.:/data/ycfeng/tmp/megatron-target-685fb8b:$PWD/megatron-sim-engine \
PYTHONDONTWRITEBYTECODE=1 \
/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -B \
tests/integration/megatron_fidelity/probe_target_full_profile_cpu.py \
--target-source /data/ycfeng/tmp/megatron-target-685fb8b \
--configuration task_memory/task_2026-11-12_megatron_trace_fidelity_migration/full_model_target_configuration_20261118w.json \
--output /data/ycfeng/tmp/target_full_profile_cpu_qualification_20261121_resume.json \
--device-capability 9 0
```

On resume, the same command was run under `timeout 60s` with `CUDA_VISIBLE_DEVICES` empty and output directed to `/data/ycfeng/tmp/target_full_profile_cpu_qualification_20261121_resume.json`. It ended with exit `124` before printing `TARGET_FULL_PROFILE_CPU_PASS 40`. The tail contained only the expected local optimizer-fallback warnings; no assertion failure was observed. This is an incomplete rerun, not a second PASS. The earlier completed task-local JSON remains the basis for the CPU-admission result.

## Limits and Next Work

- B.4 full-model functional execution remains pending for both model families.
- B.3 GPU overlap-on capture, native/fake bucket behavior, overlap attribution, and simulator validation remain pending.
- The strict Qwen formal Q6 report remains `q6_passed=false`; this result is not changed by CPU admission.
- The CPU host had no visible CUDA device. It cannot qualify GPU kernels, grouped GEMM, communication, optimizer updates, memory use, or timing.

Next, refresh live StepMind status and aggregate task GPU accounting, then prepare source-bound GPU checks for B.3 overlap and B.4 full-profile fake execution within the accepted eight-H800 Stage-B ceiling.
