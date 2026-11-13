# Qwen TE sequence-parallel correction

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Prepared the evidence-backed TE collective interception and affected native/fake boundary regression. |

## Demonstrated cause

Original two-card native/one-card fake probe at406a82c records identical QKV weight shards1536x1024 but native QKV output256x1x1536 versus fake128x1x1536; projectioninputs256vs128 and finaloutputs both128. InstalledTE1.3.0+5b90b7f source hashes exactly match inspected publicbase/linear/layernorm_linear code. Internal TE gather/reduce-scatter receives tp_groupNone in fake mode, and its helper uses physical singleton group size1. Thus configured logical TP2 does not preserve the intervening GEMM and attention sequence work. This is an observed work-identity failure, not the final per-phase timing-error calculation.

## Correction and gain

The existing MCore TE wrappers install interception of the internal collectives used by TE1.3's base/linear/layernorm_linear. FakeTP>1 reuses the existing first-dimension gather/reduce-scatter mappings; native and TP1 calls delegate to the original TE functions with the same async argument and return shape. TE1.3 callers already support a None handle for singleton operations. Initialization is idempotent. The MCore gather now uses the existing CMD communication decorator, so its communication metadata is recorded once alongside existing reduce-scatter metadata. LayerNorm stays local before the intercepted gather; gathering input outside the fused LayerNormLinear would incorrectly double local normalization work.

Gain: preserve logical TP intermediate token dimensions and record the omitted collective. No new fake remote-value substitute, scaling factor, epsilon, disabled native guard, core interface or trace format is introduced. Existing mapping values still need matched native operand/state verification; shape success is insufficient for acceptance. Scope is the inspected TE1.3 runtime and required sequence-parallel Qwen case; target-version interception remains migration work.

## Isolation

Worktree `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-te-sequence-parallel`,branch of the same name,based at406a82c. Dense baseline source and16-rank Qwen audit source remain frozen. Merge code/taskrecords into replay after the audit,then final branch after Dense stops reading source.

## CPU verification

Actual interception function and actual MCore mapping bodies are exercised with substituted TE modules and CPUtensors. Tests require both logical ranks, synchronous/asynchronous calls, native delegation including unchanged native handles,and idempotent installation. Existing routing,CMDcontrol andNVTX checks also run. Initial8interception combinations plus existing checks:52PASSED in2.62s. Added the supported TP1 delegation combinations before the final rerun. CPUversion Python3.12.13/Torch2.11.0+cu130. No real TE kernel claim from these CPUchecks.

Command: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/transformer/test_te_sequence_parallel_interception.py tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_cmd_kernel_ground_truth_nvtx.py --tb=short`. Final result:56PASSED in2.75s. Python3.9 grammar/diff checks passed.

## Affected GPU comparison

Existing probe: `tests/integration/megatron_fidelity/probe_qwen_te_sequence_parallel.py`,same native2/fake1 dimensions/seed,now initializes the training global args exactly as actual training does. Launcher `/data/ycfeng/tmp/megatron-qwen-te-sequence-fixed-launch-1113.py`,2H800/16CPU/128GB/codesign,pinned image/currentlocalmount,nodeguard excludes Dense0301. Total task requests4including Dense1and originalaudit1. Required result: all4QKV/projection layout comparisons true,finite outputs,native/fake commandsreturn0,personal creator/localNFS/image/GPU andterminal verified. Exact results will be old_qwen_te_sequence_parallel_fixed_1113a.json and old_qwen_te_sequence_parallel_fixed_submission_1113a.json. Result:PASS. Allfourlayoutcomparisonstrue;native ranks0/1 andfake rank0 outputsfinite;allsubprocessreturncodes0. QKVoutput256x1x1536andprojectioninput256x1x1024nowmatch;bothprojectionoutputs128x1x1024. exp-1113-133421-277371andreplicaSucceeded,node0401,exit0/restart0,creatori-fengyicheng,localNFS100.96.128.195matched. Launchersession16741exited0;allrecordedsourcehashesstillmatch.

## Complete-step regression prepared

Task-owned command input `old_qwen_te_trace_fit_commands_1113.json` uses the existing native-case report with DO_TRACE=True. Existing `run_old_qwen_fit.py` selects tensor_parallel logical ranks0and7,5warmup plus10measured complete steps,8F/8B/1finalization/1successful finite optimizer perstep. No runner flag added. Dry-run command `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python tests/integration/megatron_fidelity/run_old_qwen_fit.py --native-command-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_te_trace_fit_commands_1113.json --cloud-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_tp2_te_fixed_trace_fit_1113a --local-report task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_qwen_tp2_te_fixed_trace_fit_1113a.json --ranks 0 7 --cases tensor_parallel --warmup-steps 5 --measured-steps 10 --dry-run` produces exactlytwo commands,each--do-traceTrue/--train-iters15 and8microbatches. Expected communication records include the added `_gather_along_first_dim` allgather and existing reduce-scatter. Actual full-step and metadata results pending.

## Full-forward failure and RoPE correction

First trace-on regression `exp-1113-133727-836985` failed in logical TP2 rank0 during the first forward, before backward or optimizer. Apex fused RoPE raised `RuntimeError: expected input and freqs tensor have the same sequence length`. Platform phase Failed, node0162. QKV now has256rows; `RotaryEmbedding.get_rotary_seq_len` still replaced the configured logical TP multiplier2 with physical process group size1, generating128positions from the128-row local input. The old comment claimed sequence chunks were not split, contradicting the actual partitioned input and the verified QKV gather. Rank7 was not attempted. Retained original business report `old_qwen_tp2_te_fixed_trace_fit_1113a.json`; raw log `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_tp2_te_fixed_trace_fit_1113a/tensor_parallel_rank0.log`.

A regression on the actual RoPE method fails4fakeTP2/8 cases for first/intermediate pipeline inputs:128 positions instead of256/1024; nativeTP2 and fakeTP1 pass. Exact command `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/transformer/test_te_sequence_parallel_interception.py --tb=short`:4failed/16passed in2.14s, log `/data/ycfeng/tmp/megatron-te-rope-red-1113.log`. Correction removes only the physical-singleton special case and uses the existing configured TP size to recover full sequence length. This preserves native behavior and the local partition's position coverage; no arbitrary shape padding or kernel change. Affected CPU suite:64PASSED in2.98s, `/data/ycfeng/tmp/megatron-te-rope-green-1113.log`. The source runtime remains Python3.9.18/Torch2.1.2/TE1.3; CPU runner Python3.12.13/Torch2.11.0+cu130. Preparing the same two-rank15-step trace-on regression with separate1113b artifact/cache paths and preserved guard.

Failure collector `/data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1113-133727-836985 --replica exp-1113-133727-836985-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-13T05:38:00Z --end 2026-11-13T05:40:30Z --timeout 18 --output /data/ycfeng/tmp/rca-exp-1113-133727-836985` ran through the personal wrapper. Objects, live/historical Events, incident logs and existing DeepScan reads completed; no DeepScan flow. Both all-operation audit reads timed out18s; collection exited1 and remains partial. Selected redacted evidence `old_qwen_te_full_forward_failure_1113a.json`: container exit1/Error/restart0, exact Python fused-RoPE exception at05:39:29Z, platform Failed05:39:32Z; launcher stop05:39:39Z follows failure. No audited manual-stop actor or initiating stop-request time was returned, recorded UNKNOWN. The workload cause is established separately from missing platform-audit fields.

RoPE-fixed retry `exp-1113-134352-078567`, launcher99399, uses1H800/16CPU/128GB/codesign, same source/image/topology and trace-on15-step protocol, new1113b output/cache and submission names. An earlier local attempt refused an existing1113asubmission report before creating any RJob; the exclusive-file protection preserved the failure evidence. Only the new submission filename was corrected. GPU result remains pending.

## Corrected complete-step GPU result

PASS for the affected functional and communication regression. `exp-1113-134352-078567` ran on H800 node0018; platform/replicaSucceeded,exit0/restart0,creator i-fengyicheng,expected current-machine NFS and pinned company image verified. Launcher99399 exited0; all recorded source hashes match the files being committed, including the RoPE correction. Both logical TP2 rank0 and rank7 return0, each15complete steps (5warmup/10measured), every step8forward/8backward/1finalization/1successful finite optimizer update. Native NaN guard stays enabled. Rank0 gradient norms223.2364392577968–276.23703306671246; rank7 range is recorded in the selected summary. These are generated-fake-pipeline functional gradients, not matched-native state evidence.

All20measured rank-steps contain the expected BF16/logicalTP communication metadata with duration0: perstep48forward QKV gathers `[128,1024]`,96backward TE gathers of that shape,48forward projection reduce-scatters `[256,1024]` and48backward QKV reduce-scatters of that shape. Additional routing, MoE and embedding collectives remain recorded. Rank0 has200first-dimension gathers perstep including8embedding-backward gathers; rank7 has192; both have240first-dimension reduce-scatters. No metadata was dropped to force equal counts across pipeline roles. Each record has `group=tp`, `comm_func=allgather`/`reduce_scatter`, BF16 shape/dtype and duration0 under the existing fake-communication policy.

Selected result: `old_qwen_tp2_te_fixed_trace_fit_summary_1113b.json`; submission/terminal: `old_qwen_tp2_te_fixed_trace_fit_submission_1113b.json`. Full11,037,804-byte report and per-step traces remain at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_tp2_te_fixed_trace_fit_1113b/fit.json` and its rank subdirectories; SHA256 retained in the summary. The full report is excluded from Git. Two-card boundary results, original fused-RoPE failure and its CPU red/green sequence remain alongside the final pass.

Remaining limits: no matching8-GPU Qwen native audit/state replay, no3-repetition5%/10%Qwen timing acceptance, no overlap or pinned-target migration qualification. Shape and finite complete backward establish the correction's affected capability only.

## Integration verification

Merged5f85df2and38a891binto`trace-fidelity-replay-timing`afteroriginalauditda56655completed. Onlyprogress.mdappendicesconflicted;bothintentsandrecordsarepreserved. Repeatedthe64affectedCPUchecksonthemergedsource:PASS64in3.27s,log`/data/ycfeng/tmp/megatron-te-merge-green-1113.log`. Python3.9grammaranddiffcheckspass. PrimaryDensecapturecodeandlaunchersremainunchanged;finalbranchconsolidationandfullaccuracyremainpending.
