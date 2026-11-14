## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Verified failed checkpoint deletion and submitted corrected native operand successor. |
| 2026-11-15 | Record target native work/state audit CPU qualification, preserved failures, four-H800 preparation and cleanup. |

# Target Native Work and State Audit

The target entry adds `--audit-work --timing-mode off` to the existing native training command. It records the same coarse work boundaries for numerical qualification: native batch values, forward outputs, backward inputs/results, gradients before/after finalization, and optimizer/model/scheduler state. Original collective sends use the existing native operand format and the verified coalescing completion adapter. The actual initial model/optimizer/scheduler/native RNG checkpoint and pipeline receive tensors are saved separately in the personal cloud directory. No timer, native kernel, fusion setting, threshold or replay value is changed.

The audit follows target `pretrain_gpt.BATCH_KEYS` (10 fields) and the native `forward_step` pair `(output_tensor, num_tokens)`. `unwrap_model` is imported from `megatron.core.utils`. Native `optimizer.state_dict()` is fingerprinted; the old helper's `child.state[param]` lookup creates empty defaultdict entries before any update, so it is not used in this target audit. The baseline source remains frozen for its current Dense reader.

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Original CPU1115eu import | Target native unwrap import | Old training.utils import raises ImportError before execution | FAIL, preserved and fixed |
| CPU1115ev initial optimizer state | No observer-created state before updates | Original helper inserts `{0: {}}`; both root/unscale counters correct | FAIL, preserved and fixed |
| CPU1115ew corrected entry | Native CPU work and unmodified lazy initial state | Two ranks × two pipeline stages × two steps; initial state empty | PASS |
| Final CPU1115ex | Native unwrap, canonical batches, initial RNG/model/state and all boundary files | 4rank/stage cases,8complete steps,8original sends/8completed outputs,32pipeline operands; all exact | PASS |
| Counts per step | 4F/4B/1finalization/1successful optimizer | All8steps match; finite norms, cumulative unscale/scaler values and Adam moments/scheduler checks match | PASS |
| Restoration | Native functions, root optimizer, unscale/scaler and config restored | All reachable successful exits restore original functions | PASS |
| Submission preparation1115ez | One replica,4H800,32CPU,256000Mi,codesign; excluded live Dense node0195 | AST and SDK dry-run exit0; total task5H800≤8 | PASS for preparation |
| Cleanup1115fa | Preserve source/runtime/inputs/necessary red evidence |142redundant toy files removed,1,351,247bytes;366Dense and6audit hashes unchanged | PASS |

Exact final CPU command from `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis`:

```bash
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR=/data/ycfeng/tmp
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m torch.distributed.run --standalone --nproc-per-node 2 tests/integration/megatron_fidelity/probe_target_work_audit.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /data/ycfeng/tmp/megatron-target-work-audit-cpu-1115ex
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-operands-launch-1115ez.py --dry-run
```

Python3.12.13, Torch2.11.0+cu130, pinned target685fb8bd970185e9ac3283fe32a5d6667bf4b268. Original stderr logs are `/data/ycfeng/tmp/megatron-target-work-audit-cpu-1115eu.log` and `...1115ev.log`; first failing initial checkpoint/report remain in `...1115ev/stage0/initial/rank0.pt` and `...1115ev/stage0/rank0.json`. Selected final records: `target_work_audit_cpu_1115ex.json`, `target_work_audit_cpu_rank{0,1}_1115ex.json`, `target_dense_operand_preflight_1115ez.json` and `target_work_audit_cleanup_1115fa.json`. Raw CPU toy outputs were removed after validation and selected evidence retention.

CPU execution uses native F/B/loss, unwrap, RNG checkpoint structure and coalesced Gloo2. Training orchestration, optimizer facade and CUDA RNG substitution are explicit CPU fixtures. Actual NCCL, native GPU optimizer, target fake/state and formal timing remain unqualified. No simulated/predicted milliseconds are compared in this prerequisite; simulation error metrics do not apply.


## Actual native optimizer chain failure and correction

Actual4H800 audit1115ez (`exp-1115-042633-979821`) failed at04:29:17HKT, November15,2026. Native root `ChainedOptimizer` does not expose `_unscale_main_grads_and_check_for_nan`; the child `Float16OptimizerWithFloat16Params` owns unscale and scaler updates. The prior CPU facade missed the root chain. The four initial checkpoints were written, but no complete native step or reduction manifest exists. Result: FAIL, not a model/kernel/timing failure.

Independent personal API1115fe confirms Failed/containerexit1/restart0/companyimage/current-machineNFS/node0535 and1822unchanged sources; owner51140exit1 is consumed and only that reader is released. Eight RCA source queries all pass (collector owner95811exit0). Native AttributeError precedes launcher cleanup at04:29:23.023HKT; later peerSIGTERM/cleanup does not initiate the failure. Original logs/business/partial rank audits remain in personal cloud `target_dense_operands_1115ez`. Selected evidence: `target_dense_operand_failed_business_1115ez.json`, `target_dense_operand_failure_rca_1115ff.json` and `current_readers_1115fe.json`.

The exact native root chain reproduces the same CPU failure1115fg before correction. The adapter then moves only unscale/scaler observers to native `chained_optimizers`, retaining root `optimizer.step` observation. Final1115fh executes the native root `ChainedOptimizer` preparation/norm/step/state delegation. All8CPUsteps,8original sends/outputs,32pipeline operands, initial state/RNG and restoration checks pass. The child optimizer and CUDA RNG remain CPU fixtures; actual native GPU optimizer/state remains unqualified.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m torch.distributed.run --standalone --nproc-per-node 2 tests/integration/megatron_fidelity/probe_target_work_audit.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /data/ycfeng/tmp/megatron-target-work-audit-chain-red-1115fg
/data/ycfeng/envs/megatron-core020-cu130/bin/python -m torch.distributed.run --standalone --nproc-per-node 2 tests/integration/megatron_fidelity/probe_target_work_audit.py --target-source /data/ycfeng/tmp/megatron-target-685fb8b --output-directory /data/ycfeng/tmp/megatron-target-work-audit-chain-green-1115fh
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-operands-launch-1115fk.py --dry-run
```

Owner90559exit1 reproduces red; owner67898exit0 verifies green. Python3.12.13/Torch2.11.0+cu130/target685fb8b remain unchanged. `target_work_audit_chained_{red_1115fg,green_1115fh}.json` record the actual results. Successor1115fk SDK/AST passes4H800/32CPU/256000Mi/single-replica/codesign and excludes liveDense0195; no new GPU qualification is inferred.

`qualify_target_dense_operands.py` will compare initial model/optimizer/RNG/scheduler, pipeline receiver versus original peer sender, and input-only two-member reduction outputs. Native large sends/output hashes use mmap and configurable chunks, preserving normalized signed-zero identity without retaining a complete reconstructed buffer. Eighteen CPU checks match the existing whole-tensor fingerprint over FP32/FP16/BF16, SUM/MAX and chunk boundaries (`target_dense_operand_streaming_cpu_1115fd.json`, owner53635exit0). This is PASS for streaming primitives only. Full native publication validation has not run.


### Failed native checkpoint cleanup and corrected successor1115fj/fk/fl/fm

Cleanup launcher `/data/ycfeng/tmp/megatron-target-dense-failed-initial-cleanup-launch-1115fj.py` returned0 (owner57857). Independent command `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-current-readers-1115fl.py` returned0 (owner13204), confirming cleanup Succeeded/container0/restart0, personal creator, company image, localNFS and2unchanged sources. Authenticated bounded SSH cloud read confirmed the exact cleanup manifest and empty failed `samples/audit/initial`. Expected: four unused checkpoint files absent, original log/business/audit evidence retained. Actual:4files/82464472072bytes removed; PASS. The cleanup receipt now records owner0 and source release. Local disk remains217GiB available; cloud reclaimed bytes are not local disk savings.

Corrected submission command: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-target-dense-operands-launch-1115fk.py`. Personal SDK launcher runsPython3.10; actual worker selects `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (Python3.12.13/Torch2.11.0+cu130). Job exp-1115-043859-085707 uses4H800/32CPU/256000Mi,one replica,codesign,company image,localNFS and personal cloudvolume. First inspection isStarting onnode0017,1822sources unchanged, with the live1H800 Dense node0195 excluded. Launch owner26016 remains alive. Native operand/state result, complete CPU qualifier and matched fake remain PENDING; no compute/default/overlap timing acceptance inferred.


### Native success-flag MIN qualification1115fp/fq

The inspected target `training.train_step` calls native `logical_and_across_model_parallel_group`, which uses int32 MIN after the root optimizer. This is inside the recorded native work boundary. Red command: `bash /data/ycfeng/tmp/megatron-target-min-runtime-1115fp.sh /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_min_qualification_red_1115fp.json`; owner11306 exit1. The actual helper/native two-rank Gloo reduction succeeds, but the original input-only qualifier raises `ValueError: Target Dense qualification requires two-member SUM or MAX`, as predicted.

Green command: `bash /data/ycfeng/tmp/megatron-target-min-runtime-1115fq.sh /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_min_qualification_green_1115fq.json`; owner29212 exit0. Python3.12.13/Torch2.11.0+cu130. Expected: local flags False/True reduce toFalse onbothranks; original input and completed output identities match for chunk-elements1/3/16. Actual:all3configurations exact; PASS. The CUDA allocation call is explicitly replaced withCPU allocation; helper/body/actualGloo reduction are native. No GPU/NCCL, complete native publication, fake/state or timing acceptance inferred. Qualification operation table now adds the requiredMIN without changing SUM/MAX or any native operation.

CPU qualification preparation1115fo: AST and personal SDK dry-run pass (owner13734 exit0),0GPU/8CPU/32000Mi/one replica. Source hashes and nativeMIN evidence are bound in `target_dense_operand_qualification_preflight_1115fo.json`. Actual publication qualification has not started. Its large reads remain on the personal cloud volume, with mmap/chunks and progress output; no large native input is copied to the local host.
