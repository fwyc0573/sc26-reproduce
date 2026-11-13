# Corrected Qwen EP Receive Residual

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded the corrected EP failure, its numerical residuals and source-bound RCA. |

The auxiliary gradient normalization correction did not remove the exact local-send mismatch. Its class/function and actual image regression remain valid; the full GPU causal prediction failed.

Commands and environment:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-expert-receive-launch-1113k.py
timeout 60s bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1113-202234-211908 --replica exp-1113-202234-211908-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-13T12:23:00Z --end 2026-11-13T12:25:00Z --timeout 45 --output /data/ycfeng/tmp/rca-exp-1113-202234-211908-1113l
```

Actual worker:8H800/64CPU/256GB, codesign, creator i-fengyicheng, local NFS100.96.128.195:/data/ycfeng:/data/ycfeng, company image digest b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4, Python3.9.18. Source c027727. Expected complete step0:192 exchanges per rank/1536 total,8F/8B/one successful optimizer;15-step scheduler horizon preserved. This is a work diagnostic and does not substitute for5warmup/10measured/3repetitions.

| Rank | Exact exchanges | Original max difference | Corrected max difference | Verdict |
| --- | ---: | ---: | ---: | --- |
| 0 | 26 | 7.62939453125e-06 | 2.86102294921875e-06 | FAIL |
| 1 | 26 | 3.814697265625e-06 | 3.814697265625e-06 | FAIL |
| 2 | 26 | 3.814697265625e-06 | 1.9073486328125e-06 | FAIL |
| 3 | 26 | 1.9073486328125e-06 | 3.814697265625e-06 | FAIL |
| 4 | 14 | 7.152557373046875e-07 | 2.384185791015625e-07 | FAIL |
| 5 | 14 | 4.76837158203125e-07 | 3.5762786865234375e-07 | FAIL |
| 6 | 14 | 7.152557373046875e-07 | 3.5762786865234375e-07 | FAIL |
| 7 | 14 | 7.152557373046875e-07 | 4.76837158203125e-07 | FAIL |

All ranks reject layer4/microbatch0/backward_combine; splits remain exact.160 total exchanges passed exact local operands and receives; no complete step or optimizer state was produced. Platform Failed/exit1/restart0/node0042; container finished12:24:27UTC, launcher exit1 and cleanup20:24:34HKT afterward. All28 source/input hashes remain unchanged; freeze released.

Eight RCA read queries pass. Incident business marker QWEN_EXPERT_RECEIVE_PROBE False8 and exit1 identify the workload refusal, with no initiating preemption or OOM evidence in the returned records. Existing DeepScan count0. Automatic system-stop annotation is later critical-task cleanup; manual initiating stop actor/reason/time are UNKNOWN. Raw exact-bound queries remain under the local RCA directory; selected evidence is qwen_expert_receive_corrected_rca_1113l.json.

Observation: absolute tensor residuals decreased for some ranks but exact qualification remains unsuccessful. They are tensor-value differences, not milliseconds; no compute prediction/reference error is available. Inference to test: duplicate top-k token indices in native/fake index_select backward can make repeatability relevant. No source behavior, equality or timing threshold is changed by this hypothesis.

Next verification uses the actual retained native gradient at the permutation boundary and repeated execution of the same production operation, before any additional full-model retry. Native compute analyzer is independent and still owns four frozen files.
