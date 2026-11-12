# Native Pipeline Replay and Fake Recovery

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Archived failed launch RCA, one-GPU fake recovery, and exact full-gradient boundary comparisons. |

## Scenario and Commands

Native source: old_dense_replay_1112a, job exp-1112-205433-930106, four H800/codesign, TP1/PP2/DP2. Recovery: exp-1112-211529-053082, one H800/codesign, four logical ranks run sequentially. Both use Python3.9.18/Torch2.1.2/CUDA12.1 and the pinned company image. GPT32/hidden4096/FFN16384/vocab51200/seq256/FP16, GBS8/MBS1, two complete steps. Both initial loss scales128; this is an input for finite optimizer execution, never a timing coefficient.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-replay-1112a-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-replay-1112b-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-inspect-active-recovery.py
/usr/bin/python3 /data/ycfeng/tmp/megatron-read-dense-recovery.py
/usr/bin/python3 tests/integration/megatron_fidelity/compare_dense_work_audits.py --native-evidence /data/ycfeng/tmp/megatron-dense-replay-1112a-evidence.json --fake-evidence /data/ycfeng/tmp/megatron-dense-replay-1112b-evidence.json --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_replay_1112b_comparison.json
```

The exact worker commands are in old_dense_replay_1112a.json and old_dense_replay_1112b.json. Recovery excludes native execution and uses the existing native_pipeline_replay directory from1112a. Native tensors are copied into the existing step/microbatch scaling cache before each fake rank. Audits perform CPU tensor copies and hashes; their timings are excluded from acceptance.

## Results

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Native execution | Finite complete steps | All four ranks2 steps/4F/4B/one optimizer; finite successful updates | PASS for execution |
| Recovery startup | Physical world1; no port collision | Direct Python with env TCPStore port0; all four fake ranks returned0 | PASS |
| Existing regression suite | All pass | 64/64,6.08s, one dependency warning | PASS |
| Complete work | Match exact rank/step/microbatch | All four fake ranks, both steps4F/4B and one optimizer | PASS |
| Batch and pipeline values | Exact fingerprints | All batches and input/output/output-gradient tensors match corresponding native rank and step | PASS |
| Accumulated pre-DP gradients | Full per-parameter identity | Rank0/1:194/194 each step; rank2/3:195/195 each step, exact | PASS for backward work |
| Final gradients before optimizer | Match native | 0/194 or0/195 match; fake has no finish_grad_sync boundary | FAIL |
| Scaling factor | Match logical dense DP2 | Native0.5; fake1.0 | FAIL |
| Full optimizer state | Matching reduced gradients and global norm | Not established; complete finalization is still missing | PENDING |
| Formal timing | Matched, qualified5/10/3 | Not run | PENDING |

Recovery personal API: creator i-fengyicheng, exact local-worktree NFS source100.96.128.195, Succeeded, exit0/restart0. Original native audits remain valid despite its later fake startup failure. Complete pre-DP identity localizes the measured gradient difference after backward; it does not prove that absent DP/shared reductions are interchangeable with local computation. Norms are recorded in the comparison JSON; they are gradient quantities, not compute durations. No predicted/actual compute pair exists here; absolute/relative timing errors are unavailable.

## Failure RCA and Launch Correction

Original fake rank0 failed before setup on2026-11-12 at13:04:58Z (21:04:58HKT): TCPStore bind EADDRINUSE36575. Native finished both steps beforehand. Container exit1/Error/user command exit1, platform Failed at13:05:01Z, node gpu-h800-0524. The empty fake audit is not gradient evidence.

Exact-object collector command:

```bash
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -u -B /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1112-205433-930106 --replica exp-1112-205433-930106-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-12T13:04:00Z --end 2026-11-12T13:06:00Z --timeout 12 --output /data/ycfeng/tmp/rca-exp-1112-205433-930106-a
```

Six query groups succeeded: live/historical job and replica events, incident logs, existing DeepScan. Incident logs contain explicit OLD_DENSE_FIT_FAIL fake_rank0 and ExitCode1. Both all-operation audit requests timed out12s; existing DeepScan count0. Exact UIDs/query coverage and selected responses are in old_dense_replay_1112a_failure_rca.json. No positive OOM/preemption evidence appears in these returned records; coverage does not exclude unrelated unsampled events. Port owner and initiating stop actor/reason/request time remain UNKNOWN; workload failure is independently established.

Official PyTorchv2.1.2 rendezvous.py accepts port0 for the env rank0 TCPStore. Its elastic agent api.py selects a free socket port and closes it before the worker binds. The observed collision is established; competition during that gap is an inference, with no identified owner. Direct single-process initialization delegates binding to TCPStore with port0. CPU Torch2.11/gloo/store probe allocated34171 and reduced7 exactly; actual Torch2.1.2 GPU recovery validates this launch path. No retry or fixed-port substitution was added. The existing controls caller now propagates the same environment; its command dry-run passes, with no new controls timing claim.

Cloud source: /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_replay_1112a/; recovery: .../old_dense_replay_1112b/. Native was not rerun for launch recovery.
