# Qwen Native Window Reduction Qualification Failure

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Preserved the first full-window fixed-schedule failure and independent terminal observation; diagnosis pending. |

The CPU qualification of `expert_replicas/repetition0` failed before completing a reduction step. This is a numerical input replay qualification failure, not a timing result. The historical two-step ring remains unchanged.

- Native work: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_native_formal_inputs_1114ew/expert_replicas/repetition0/native_work.json`.
- Native work SHA256: `cfa25049e497ef9f8cbcf2634b442fa63ad83c738f7de88223403fe9c8dfe055`.
- Failed CPU job: `exp-1114-233957-034911`, replica suffix `cfcd2084`, node `gpu-h800-0304.host.platform.shaipower.com`; owner60715 exit1 was consumed before this continuation.
- Runtime: company image Python3.9.18;0GPU/8CPU/64GB/codesign, source/image identity retained in `qwen_expert_window0_inputs_submission_1114fd.json`.
- Exact worker and commands: `qwen_expert_window0_inputs_1114fd.json`; script `tests/integration/megatron_fidelity/qualify_qwen_reduction_replay.py`.
- Expected: every complete native rank/step operand replay reproduces its output identity with the fixed historical schedule; only then publish readiness.
- Pipeline: **PASS**,960 tensors,504634240 bytes. Reuse this output.
- Reductions: **FAIL**,`ValueError: Replayed local-plus-remote reduction differs from native`; no completed step marker. Failing rank/step/ordinal not yet established.
- Experts: **NOT EXECUTED** by the original worker; independent qualification is pending.
- Original logs: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_expert_window0_inputs_1114fd/{pipeline,reductions}.log`.

Independent terminal inspection command:

```bash
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-dense-current-inspection-1114eq.py exp-1114-233957-034911
```

Observed personal API phase and replica phase: Failed; workload traceback and `ExitCode=1`. Source release and incident-bound RCA remain pending. Native GPU capture continues independently; it must not be stopped or rerun to diagnose an already captured operand. No arbitrary scaling, output copying, per-element tree selection or equality relaxation is authorized.

Independent source/terminal verification **PASS**: `ended_owner_verification_1114fh.json` verifies creator, image, NFS, Failed/exit1/restart0 and all13 input hashes; freeze released. Python launcher inspection used the established personal Python3.10.6/brainpp2.8.6 environment.

Incident RCA **PASS for collection**, not a numerical root-cause verdict: `qwen_window_reduction_failure_rca_1114fh.json` binds job/replica UIDs and node0304 to15:43–15:47UTC. All8 read sources succeeded, including6/5 historical events,10/1 all-operation audits and an empty existing DeepScan list. The native workload traceback at15:44:56UTC precedes system cleanup at15:44:59UTC and job finish15:45:00UTC. Startup FailedMount events occurred before successful business startup; no positive preemption/OOM/eviction evidence appears in the returned coverage. Manual-stop actor/reason/time remain UNKNOWN. Collector owner97969 exit0; exact command:

```bash
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-window-failure-collector-1114fh.py
```

A new one-collective diagnostic uses the unchanged `DenseReductionReplay`, exact peer-input identities and exact saved native-output identity. It records failing rank/step/ordinal, differing element count, absolute/relative errors and historical operand identities. Its CLI and Python3.9 grammar pass locally. Actual company execution is pending in the independent expert/diagnostic CPU job. Original pipeline/reduction outputs are preserved.
