## Modification History

| Date | Change |
| --- | --- |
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
