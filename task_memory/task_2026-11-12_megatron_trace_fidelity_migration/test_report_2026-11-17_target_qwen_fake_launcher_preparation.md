## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded actual CPU qualification submission and prepared strict fake launcher. |

# Target Qwen strict fake launcher preparation

Preparation PASS; actual qualification and strict fake GPU execution remain pending.

The worker and submitter reuse the successful target Dense lifecycle with the existing target Qwen strict entry. The submitter requires source-bound successful native and CPU qualification receipts, queries actual terminal/container states, preserves original local NFS/company image and checks submitted resource receipts against the8-H800 B ceiling. The worker checks original sources/canonical cloud native and qualification hashes before startup, verifies one visible H800, executes the existing strict entry and publishes selected complete state/MoE verdicts plus raw fake log to cloud. It does not copy original reduced outputs or alter arithmetic/capture.

## Validation

- CPU interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13. `PYTHONDONTWRITEBYTECODE=1 <python> tests/integration/megatron_fidelity/run_target_qwen_fake_work.py --help > /data/ycfeng/tmp/megatron-target-qwen-fake-worker-help-1117ad.log`: exit0, PASS. Two actual sources parse with ast.parse, PASS.
- Personal SDK interpreter `/data/ycfeng/tmp/stepmind-env/bin/python`, Python3.10.6, through `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh`. Script `tests/integration/megatron_fidelity/submit_target_qwen_fake_work.py` with native receipt/business1117l, qualification receipt/report1117aa, tensor_parallel/rank0, cloud `target_qwen_tp_strict_fake_1117ad`, local submission/business1117ad, exact three latest GPU-resource receipts (nativeQwen1117l/targetDense1115hr/oldDense1115as),cpu8/memory128 and `--dry-run`. Full generated recipe/resources: `target_qwen_fake_launcher_preparation_1117ad.json`. Expected1H800/8CPU/128GB/one replica/worker-localcache/originalCUBLAS recipe: actualmatchingPASS. Dry-run does not read missing qualification output, claim readiness or submit.
- Existing original CPU command parsed with shlex produces cloud qualification path `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_qwen_tp_operands_1117aa/qualification.json`: PASS. No guessed new cloud input path.
- Existing actual operand CPU jobs: expert `exp-1117-012120-994876`/owner2713; TP `exp-1117-012121-014991`/owner11257. Both0GPU/16CPU/64GB submitted after35e9f54 and verified independent personal creator/localNFS/source hashes. Latest live evidence1117ae: expertRunningcpu0118,TPStartingcpu0122/ContainerCreating. NoqualificationPASS yet; launchers stayalive and sourcesremainfrozen.
- Cleanup successful receipt fixture:6files/6442bytes, active1676unique hashesunchanged before/after, requiredinitializer420480320bytes retained. Inventory `target_qwen_receipt_fixture_cleanup_1117af.json`.

No timing predicted/actual/error applies to preparation. Fake state, formalcompute/default/observer/overlap, full-modelB andA/P7 remain incomplete. No GPU job was created by this preparation.

Latest exact personal inspection `target_qwen_operand_live_1117ah.json`, observed2026-11-16T17:28:06.947091Z (November17 01:28HKT), shows bothactualCPUjobsRunning/containerRunning/restart0/correctimage/localNFS and1676/1675unchangedhashes. Logtail expertreachesMoErank7 andTPrank3; this partialtail is not a completecount orPASS. Bothowners remainalive; actualCPUbusiness publication remainspending.
