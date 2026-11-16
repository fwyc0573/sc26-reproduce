# Target Qwen Compiled Backward Determinism

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Preserved first CUDA failure, reproduced the compiler check on CPU and qualified the scoped correction. |

The first target Qwen native run failed before its first complete step. Torch AOTAutograd generated a backward graph during forward with deterministic=False, then the old diagnostic wrapper executed it with deterministic=True. The same exact RuntimeError occurs with three CPU tensor elements and the actual aot_eager compiler backend in Torch2.11. The failure is an observer/runtime compatibility issue; it is not evidence of a communication placement defect or a native numerical mismatch.

The correction moves the target observer's existing deterministic context from individual backward calls to their enclosing train_step. Forward compilation and backward execution now share the setting. No compiler/fusion function is replaced or disabled; default diagnostic-off execution retains the caller's False setting. The scope is explicitly recorded as deterministic_graph_scope=train_step in business and collective metadata. The old version's backward-only observer and original failed target results remain retained. This state-audit diagnostic is separate from default-algorithm timing acceptance.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Native first run | Complete 2cases x8ranks x15steps | expert_replicas first backward fails; tensor_parallel not started | FAIL |
| CPU AOT False forward / True backward | Reproduce exact native error | Same RuntimeError | PASS for RCA; red exit1 |
| CPU AOT False/False | Compiler retained, gradient equals eager | CompiledFunctionBackward, exact | PASS |
| CPU AOT True/True | Compiler retained, gradient equals eager | CompiledFunctionBackward, exact | PASS |
| Corrected actual target wrapper/Gloo2 | 24 boundaries,8 cached native mapping calls | 24/8 exact | PASS |
| Compiled gradients under corrected wrapper | Four compiled CPU forward/backward calls | Four eager-exact gradients | PASS |
| Default setting and exception lifetime | False remains False; all functions/aliases restored | PASS on both ranks and native failure injection | PASS |
| SDK/source readiness | H800/codesign8GPU/64CPU/256000Mi, RDMA defaults, all existing prepared inputs unchanged | PASS | PASS |

Exact CPU commands:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/megatron-compiled-backward-red-1117f.py
/data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/tmp/megatron-compiled-determinism-matrix-1117h.py
timeout 60s bash /data/ycfeng/tmp/megatron-target-qwen-compiled-cpu-1117k.sh
```

Python3.12.13/Torch2.11.0+cu130, no conda activation. Persistent probe tests/integration/megatron_fidelity/probe_target_qwen_parallel_inputs.py uses actual target training/schedule functions with declared CPU allocation fixtures for target mappings, real Gloo2 primitives and real AOTAutograd. The changed wrapper is capture_target_qwen_parallel_inputs.py. Native business inspector run_target_qwen_native_work.py checks the declared graph scope as well as every backward mode. Launcher readiness uses final target_qwen_compiled_parallel_cpu_1117k.json and existing source-bound configs/datasets/constructors. Initial IK was a valid direct-Gloo test but lacked a compiled autograd call; it cannot qualify this runtime coupling.

The first corrected I probe passes24/8/four compiled gradients. J adds a default-path check whose empty synthetic capture fails publication because the recorder creates its directory only after a real collective; J's original log and fixtures are preserved. K corrects only that fixture to perform an actual Gloo reduction, then all checks pass. The production recorder was not changed for this unreachable empty native-step case. This is not a retry of the CUDA job; no additional GPU allocation preceded CPU readiness.

GPU run exp-1117-002331-014194: personal i-fengyicheng,8H800/node0320/company image b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4/local NFS100.96.128.195:/data/ycfeng:/data/ycfeng. Original native log SHA93498a4a3179b623acfb05deb80b64bfa06a66700076635988f43bf94599d714 remains in personal cloud target_qwen_native_work_1117c/expert_replicas.log. Ranks4–7 report the compiler check, torchrun terminates the other ranks, container exits1 at2026-11-16T16:26:43Z (November17,00:26:43HKT), RJob becomesFailed at16:26:45Z, launcher50247 exits1 and invokes later cleanup at00:26:47HKT. All1668 source hashes pass; all8GPU containers have ended and source freeze is independently released.

RCA command: `bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1117-002331-014194 --replica exp-1117-002331-014194-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-16T16:25:00Z --end 2026-11-16T16:28:00Z --timeout 45 --output /data/ycfeng/tmp/megatron-qwen-native-rca-1117g`. All eight queries succeed: live/historical job+replica Events,31 incident log rows,9RJob/1Replica all-operation audits and no existing DeepScan. The business traceback is in the workload's own cloud log; platform incident logs retain wrapper lifecycle. InitialFailedScheduling precedes startup. Retained queries show no positive preemption/OOM evidence. A manual stop initiator is UNKNOWN; later critical-task cleanup is not the cause. Exact UID bindings/query coverage and original traceback are in target_qwen_first_failure_rca_1117k.json.

CPU green does not qualify native CUDA deterministic kernels, complete Qwen state, strict fake, routing/aux-loss fidelity or timing. The new native successor must complete in a separate output directory under the same eight-H800 ceiling before those conditions can pass.
