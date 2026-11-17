## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded full original TP CPU qualification and expert communication diagnostic. |

# Original target Qwen tensor-parallel operand qualification

Full TP original-input CPU qualification PASS. Target strict fake/state and all timing acceptance remain pending. Expert communication probe executed successfully but did not reproduce the original native output.

## Commands and environment

Worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions`, scalar code commit `c1abbf5`. Personal launcher Python3.10.6/brainpp2.8.6; worker mounted Python3.12.13/Torch2.11.0+cu130 in the original company image digest. Full exact commands/image/source identities are in `target_qwen_tp_operand_submission_20261117c.json` and `target_qwen_nccl_probe_submission_20261117d.json`.

TP command: `submit_target_qwen_operands.py --native-submission <core020-task>/target_qwen_native_work_submission_1117l.json --native-work-report <core020-task>/target_qwen_native_work_business_1117l.json --case tensor_parallel --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_tp_operands_20261117c --submission-report <task>/target_qwen_tp_operand_submission_20261117c.json --local-report <task>/target_qwen_tp_operands_20261117c.json --threads 16 --chunk-elements 1048576`.

Logs `/data/ycfeng/tmp/sc26-target-tp-owner-20261117c.log`, `/data/ycfeng/tmp/sc26-nccl-probe-owner-20261117d.log`. Probe launcher `/data/ycfeng/tmp/sc26-submit-nccl-probe-20261117d.py`; retained worker `tests/integration/megatron_fidelity/probe_target_qwen_reductions.py`.

| Check | Required | Actual | Verdict |
| --- | --- | --- | --- |
| TP original initialization/pipeline/MoE/parallel/reduction inputs | Complete8ranks×15steps; every retained input identity and reconstructed completed output exact |120ranksteps,960pipeline,120MoE snapshots,65880parallel boundaries,3993unique reductions; passed/execution_completed true | PASS |
| Reduction coverage | Actual sizes1/2/4/8; one scalar tree for all15steps per group |120/3750/92/31unique calls respectively | PASS |
| TP CPU resource and completion |0GPU; successful platform/container/owner; unchanged source | exp-1117-210326-311423 Succeeded/exit0/owner0,1679hashes exact | PASS |
| Expert original-operand diagnostic | Record standalone and coalesced hashes for both original large buffers | Both modes agree; both differ from original for81999360 and82000384FP32 values | FAIL for reproduction; diagnostic completed |
| Expert diagnostic execution |4H800/codesign/personal; no platform NCCL overrides except debug logging | exp-1117-210634-131228 Succeeded/exit0/owner0,NCCL2.28.9,1676hashes exact | PASS, sources released |
| Independent current identity/release | Personal creator/localNFS/savedexit0/source unchanged | Both exact; `target_qwen_cpu_probe_release_20261117f.json` | PASS |

The four-GPU probe reconstructs each selected four-member group independently; it does not reproduce the original eight-rank model's communicator history or physical topology. No algorithm claim follows from its mismatch. The diagnostic inherited `NCCL_NVLS_ENABLE=0`; no environment value was changed to force an algorithm. Independent0GPU job exp-1117-213442-483685 Succeeded/containerexit0/launcherexit0: all four canonical publications (TPqualification/probe/diagnoses a,b) hash exactly match local evidence. The fifteen original two-element FP32 SUM calls share two fixed trees. Actual probe logs select RING/SIMPLE/16channels/cycle0123. This establishes the probe configuration only. Selected full TP verdict is archived in `target_qwen_tp_operands_verified_20261117g.json`; the19MB complete report remains local and canonical cloud evidence, outside Git. TP rank0 strict fake exp-1117-213604-335163 is now submitted after successful original qualification and canonical check,1H800/8CPU/128GB; actual state verdict pending.
