# Target Qwen CPU Configuration Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded both target configuration cases and independent source/field verification. |

## Scope and environment

Pinned target `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, source `/data/ycfeng/tmp/megatron-target-685fb8b`. Interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13, Torch 2.11.0+cu130, TE 2.20.2. CPU host has no CUDA device. No GPUs were allocated.

`tests/integration/megatron_fidelity/prepare_target_qwen.py` derives native training arguments from `qwen_native_formal_inputs_1114ew.json`, removing only existing observer arguments through one table. Native `pretrain_gpt.parse_and_validate_args`, model config conversion, runtime services, tokenizer vocabulary resolution and full config validation run for both actual eight-rank workloads. The declared device-property major/minor 9/0 fixture satisfies CPU metadata queries only.

## Commands and conditions

```bash
bash /data/ycfeng/tmp/megatron-target-qwen-runtime-1115gh.sh   --target-source /data/ycfeng/tmp/megatron-target-685fb8b   --native-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/qwen_native_formal_inputs_1114ew.json   --device-capability 9 0   --output /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-native-mp-analysis/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_configs_cpu_1115gk.json
```

Expected: two cases, eight ranks each, eight microbatches per rank; native training arguments and ordinary model top-k routing configuration preserved. Actual: exit 0, `TARGET_QWEN_NATIVE_CONFIGS_CPU_PASS 16`. Independent standard-library verification compares all 26 recorded core fields at all 16 ranks with explicit expectations, re-derives arguments from each actual command, checks train/LR-decay 15 and TE transformer implementation, and recomputes four source hashes and the native report hash. Result: PASS in `target_qwen_configs_verified_1115gl.json`.

Both cases retain 12 layers, hidden 1024, FFN 3072, 16 heads, KV 128, four query groups, 32 experts, expert FFN 512, top-k 4, grouped GEMM, all-to-all, aux-loss 0.001, RMSNorm, SwiGLU, QK layernorm and BF16. TP is 1/2, PP2 and EP2; expert TP follows TP, sequence parallel is disabled at TP1 and enabled at TP2. `moe_router_force_load_balancing=False`, `moe_router_force_biased=None` both preserve ordinary routing. The independent verifier originally expected False for the latter; that expectation was corrected without changing production configuration.

## Preserved failures

| Attempt | Actual result | Cause and evidence |
| --- | --- | --- |
| 1115gh | FAIL, exit 1 | Native GroupedGEMM metadata queries CUDA on CPU; original source and report retained. |
| 1115gi | FAIL, exit 1, despite green filename | First eight ranks pass; second actual command uses a different observer entry; fixed first-Python-entry extraction, retaining one observer argument table. |
| 1115gj | FAIL, owner89379 exit 1 consumed | TP validation queries device properties separately; preserved report/log/source. |
| 1115gk/gl | PASS, owner52400 exit 0 previously consumed | One declared major/minor fixture serves both actual native queries; all configurations independently verified. |

Original sources: `/data/ycfeng/tmp/megatron-target-qwen-configs-original-source-1115gh.py`, `/data/ycfeng/tmp/megatron-target-qwen-configs-source-1115gj.py`. Final log: `/data/ycfeng/tmp/megatron-target-qwen-configs-cpu-1115gk.log`.

## Verification limits and next gate

This establishes target CPU configuration/runtime-service compatibility only. It does not establish dataset readiness, model constructor correctness, actual H800 routing/expert arithmetic, native training, strict fake state, communication or timing acceptance. Stop extending this passed CPU prerequisite; next prepare native dataset/constructor dependencies while the existing GPU consumers finish.

Current personal API inspection `current_readers_1115gm.json`: both current jobs Running, 366/1822 source hashes unchanged, expected local NFS/company image, aggregate 5 H800 <=8. Exact cloud read `running_consumers_progress_1115gp.json`: native 6/15 iterations and 24 completed rank-step collective manifests; complete native business and rank audits absent. The earlier 1115gn glob guessed the wrong filename; its zero manifest count is invalid instrumentation coverage, not a zero native-work observation. Keep both launchers alive.
