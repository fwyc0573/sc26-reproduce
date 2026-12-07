# Ticket11 fresh full-profile GPU execution

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Added actual GPT last-stage and Qwen stage0 results; 3/4 fresh functional representatives verified, whole-ticket remains open. |
| 2026-12-07 | Recorded the first actual fresh capture and offline simulator consumption; remaining representatives are open. |

Actual result: GPT-175B stage0, source rank0, passes the existing functional B.4 contract. As of the additional results below, three of four required fresh captures have passed the functional contract; whole Ticket11 remains in-progress. Independent artifact review is pending in the companion review. Scope is `single_gpu_fake_capture_stage_replicated_offline_sim_smoke`; `formal_timing_fidelity=false`.

| Required observation | Actual result | Verdict |
| --- | --- | --- |
| Fixed target | core_v0.20.0 / 685fb8bd970185e9ac3283fe32a5d6667bf4b268 | PASS |
| Actual capture / training work | 48 forward, 48 backward, one update, three optimizer CMD records | PASS |
| Native-style bucket metadata | 38 buckets, DP world16 | PASS for functional metadata |
| Actual simulator intake | 48 microbatches, replica world2, completed_ranks=[0,1], no_pending_work=true | PASS |
| Source closure and release | 48/48 receipt pins, 29/29 simulator pins; unchanged=true, owner exit0, released=true | PASS |
| Worker | Python3.12.13 / Torch2.11.0+cu130 / CUDA13 / one NVIDIA H800 | Observed |
| Platform and container | exp-1207-131135-374901 Succeeded, exit0, restart0, gpu-h800-0195; 14:13:56–14:15:43 HKT | PASS |
| Gradient numerical value | grad_norm=Infinity, grad_norm_finite=false | Observed; numerical qualification=false |
| Matched distributed timing | No matched actual distributed measurement | NOT RUN; errors undefined |

Exact launcher command (personal rjob_env.sh initialized first, STEPMIND_BACKEND=rjob, integration directory and /data/ycfeng/steptron on PYTHONPATH):

```bash
/data/ycfeng/tmp/stepmind-env/bin/python -B /data/ycfeng/tmp/ticket11-fresh-20261207/launch.py gpt175b 0
```

Controller Python3.10.6; workload /data/ycfeng/envs/megatron-core020-cu130/bin/python (Python3.12.13). Submission used local StepMind Python RJobBackend, codesign/H800, pinned company image, creator i-fengyicheng and current-machine NFS100.96.128.195:/data/ycfeng:/data/ycfeng. Existing receipt retains final resource and mount evidence. Read-only platform verification used inspect_current.py with inspect_job(...,replicas=True) and logs_replica; selected business JSON was read through personal SSH only.

Business source: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/b4_full_profile_fake_20261207/20261207m3_gpt175b_rank0/business.json; SSH read-only mapping /mnt/ws-jfs/ycfeng at the same suffix. Exact size2,634,152 bytes, SHA25609157e15af2d1d3c2a5fc222ffeb6e6ec115e9bb7387618af4c75136c5ae987f. Retained local selected readback is /data/ycfeng/tmp/ticket11-fresh-20261207/gpt175b-rank0-business-readback.json; durable compact result target_full_profile_fake_result_20261207m3_gpt175b_rank0.json retains input/prepared/source hashes and omissions.

The existing fake worker does not execute actual collectives, so its gradient values do not establish numerical correctness. Infinity is disclosed and is not promoted into a numerical PASS. The offline simulator actually executes with replicated stage topology world2; full PP/TP/EP/DP/MP domains are explicitly omitted. Source world1024 describes the capture configuration only. Predicted step12209ms has no matched actual value; absolute and relative fidelity errors are undefined. No new test suite was needed for this artifact-only checkpoint; exact actual artifacts and all77current hashes were checked by record_rank0.py.

GPT source rank896 has owner exp-1207-141850-381957, launcher session20833; Qwen3-A30B rank0 has owner exp-1207-142146-514064, launcher22289. Their submission is not business acceptance. Qwen source rank224 and four Dense diagnostics remain subject to the existing admission and aggregate8H800 ceiling. Preserve all active launchers and their frozen sources.


## Additional actual representatives

Both additional receipts released normally, with platform Succeeded, owner exit0, source_hashes_unchanged=true; each current48-pin receipt and29-pin simulator closure was checked. Actual offline engine execution completes logical ranks[0,1], no pending work, at the admitted full48/32 microbatches. All scope and omitted-domain limitations above still apply.

| Case / source representative | Job | F / B / update / optimizer CMD | Buckets / DP world | Observed gradient norm | Simulator predicted ms; actual unavailable |
| --- | --- | --- | --- | --- | --- |
| GPT175B last-stage rank896, stage7 | exp-1207-141850-381957 | 48 /48 /1 /3 | 1 /16 | 0.0, finite; not numerical qualification | 13533.94; errors undefined |
| Qwen3-A30B stage0 rank0 | exp-1207-142146-514064 | 32 /32 /1 /3 | 4 /16 | NaN, nonfinite; not numerical qualification | See compact exact result; errors undefined |

Commands use the same established launch.py with arguments `gpt175b 896` and `qwen3_a30b 0`. Exact cloud business suffixes are `20261207m3_gpt175b_rank896/business.json` and `20261207m3_qwen3_a30b_rank0/business.json` under the same B.4 cloud root. SHA256 and sizes: GPT last-stage `9bf8d4796a7054c206177733b64e17dcc047ed88181b02199ef89db062ac24af`,2,684,095bytes; Qwen stage0 `2ed8740a0efc4928e4d840dcb74526bdc867c9c77fdfff68ab3b6a5b77b8ff64`,2,063,110bytes. Compact exact result files use `target_full_profile_fake_result_20261207m3_<case>_rank<rank>.json`. Selected local readbacks, exact SSH readers and `record_additional.py` are retained under `/data/ycfeng/tmp/ticket11-fresh-20261207`.

The fourth representative, Qwen rank224, is submitted as exp-1207-142820-516308, launcher99795, not yet accepted at this checkpoint. The first Dense rank0 executor failed before job/reservation creation on serialized cloud mount validation. This is a separate09 blocker and is not a B.4 failure. The original failed launch log is retained; fix preparation uses actual SDK output without touching active frozen source.
