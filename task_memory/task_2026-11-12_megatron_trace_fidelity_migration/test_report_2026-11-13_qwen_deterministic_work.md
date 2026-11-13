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
| Actual deterministic backward modes | Eight true values per rank-step | Native runner checks each retained raw audit | PASS; independently rechecked by completed operand preparation |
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


## Completed CPU operands and actual-input command verification

Job `exp-1113-214259-617821`, launcher83289, Succeeded/containerexit0/restart0/launcherexit0. Actual node0316, creator `i-fengyicheng`, exact company image/localNFS; all8source/input hashes unchanged and freeze released after personal API/business verification. Container start13:46:54Z, finish13:47:11Z. Both independent preparation commands exited0. Runtime Python3.9.18/Torch2.1.2, as recorded in the pipeline and expert reports.

| CPU check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Pipeline tensor count | 128 | 128,16 per each8rank | PASS |
| Pipeline retained bytes | Record actual | 67,284,352 | Observed |
| Expert step0 boundary count | 384 | 384 | PASS |
| Dispatch/combine/combine-gradient assemblies | All exact | All384 exact on all three checks | PASS |
| Native backward modes | 8 true values per each16rank-step, forward initial modefalse | CPU preparation reread all8raw audits and checked all16steps | PASS |
| Input provenance | Readiness tied to this native business report | SHA256 and raw-audit identities checked | PASS |

Artifacts: `qwen_deterministic_pipeline_ready_1113u.json`, `qwen_deterministic_expert_ready_1113u.json`, `qwen_deterministic_operands_ready_1113u.json`, `qwen_deterministic_operands_submission_1113u.json`. Cloud preparation outputs: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_deterministic_operands_1113u`.

Exact preparation command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-deterministic-prepare-launch-1113u.py`. Its two child commands are retained in READY and the submission receipt.

The prepared one-H800 launcher `/data/ycfeng/tmp/megatron-qwen-deterministic-fake-launch-1113v.py --dry-run` passed with actual successful CPU/native prerequisites, not synthetic business inputs. The actual-input probe command dry-run used `/data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python`, replaced only the company's worker interpreter for command construction, and verified one logicalrank0 command, train/decay2, one replaystep, minwarmup0 and a single deterministicbackward flag. Exact command output: `/data/ycfeng/tmp/megatron-qwen-deterministic-fake-commands-1113v.json`; launcher record: `/data/ycfeng/tmp/megatron-qwen-deterministic-fake-dry-run-1113v.json`. PASS;33source/input files will be frozen at submission. Actual GPU local gradients, complete propagation, DP/state and all timing acceptance remain pending.


## Actual one-H800 strict fake result

Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-deterministic-fake-launch-1113v.py`. Exact worker command and all33frozen source/input hashes are retained in `qwen_deterministic_fake_submission_1113v.json`.

Job `exp-1113-215002-453934`, source532581e, launcher8288, oneH800/8CPU/64GB/codesign. Platform and replica Succeeded, nonempty containerexit0/restart0, launcherexit0. Actual node0002/companyimage/currentlocalNFS/creator checked by the personal API. Container start13:50:58Z, finish13:51:45Z. All33hashes verified unchanged and freeze released. Both actual raw audits report NVIDIA H800, Python3.9.18, Torch2.1.2, initial deterministicmodefalse and eight deterministicbackwardtrue calls. This47-second container runtime includes setup, replay and observation and is not compute timing evidence.

| Work/state check for rank0 step0 | Expected | Actual | Result |
| --- | --- | --- | --- |
| Initial parameter identities | All exact | 55/55, no missing/extra/mismatches | PASS |
| Expert exchange checks | 48 boundaries×4 exchanges=192 | 192; splits/localinput/receive all exact; no rejection | PASS |
| F/B/finalization/optimizer calls | 8/8/1/1 | 8/8/1/1 | PASS |
| Batch/pipeline/modulelayout/MoE records and forward values | All exact | All exact | PASS |
| Pre-DP parameter gradients | All exact | 55/55 exact | PASS |
| Post-DP and pre-optimizer gradients | All exact for complete-state qualification | 0/55 exact on each boundary | FAIL; complete state remains unqualified |
| Optimizer state | Exact | Nonexact | FAIL |
| Scheduler before step | Exact | Exact | PASS |
| Model weights after optimizer | Interpret with learning rate | Exact, but all three parameter groups have lr0 | Does not qualify optimizer update/state |

The local-gradient result is stronger than a successful subprocess: the complete expert exchange sequence passed, and all55parameter gradients match before any DP synchronization. Observations support default expert accumulation variation as the cause of the original rank0 early backward refusal; matching deterministic algorithms on both sides removes it through the complete first backward step. Other ranks, later optimizer steps and ordinary default-algorithm timing remain unverified.

The first remaining value mismatch is after DP reduction. Both native/fake buffers use gradient_scaling_factor0.25; the fake audit confirms post-DP values equal its local scaled gradients. Inspected `Bucket.start_grad_sync` scales locally and returns a metadata-only handle in fake mode, while native executes the real all-reduce. This supports missing remote reduction contributions as the next work/state gap. Nativegradnorm175.34038569163747 and fake40.58492612487303 are state observations, not milliseconds or compute timing errors. No arbitrary factor or tolerance change is applied.

Artifacts: `qwen_deterministic_fake_1113v.json`, its submission/consumption receipt, and `qwen_deterministic_step0_state_1113v.json`. The selected state evidence records exact source audit hashes, actual modes/runtimes, scaling factors, group learning rates and scheduler; raw audits stay in their cloud directories. GPU comparison directory: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_deterministic_fake_1113v`.

Next: capture actual native DP/expert-replica/optimizer collective operands using the existing strict reduction mechanism, validate them before fake allocation and reconstruct remote contributions only after exact local-input checks. The existing Dense capture/replay is limited to two-member groups and must account for the actual four-member Qwen dense DP group. Complete state, formal5%/10%, profiler perturbation, overlap, migration/B/A and skills remain pending.
