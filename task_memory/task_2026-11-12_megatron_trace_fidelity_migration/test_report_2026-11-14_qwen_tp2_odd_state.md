# Qwen TP2 Odd-Rank Complete State Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Verified the completed odd-rank job, full two-step state equality and independent source release. |

The corrected fake loader and logical TP gradient filter pass the actual two-step deterministic-backward execution for ranks1/3/5/7. Together with retained even-rank evidence, all eight TP2 ranks have complete two-step state qualification. This is not a formal compute, default-algorithm, overlap or step-time acceptance result.

GPU job `exp-1114-170417-927467`: four H800,32CPU,256GB,codesign,creator `i-fengyicheng`,node `gpu-h800-0175.host.platform.shaipower.com`. Worker ran 2026-11-14 17:05:04–17:06:34 HKT; container exit0/restart0, replica/RJob Succeeded. Owner session72575 exited0. Company image digest and current-machine NFS match the receipt. Python3.9.18/Torch2.1.2. No dependency preparation was performed on the GPU worker.

| Rank | Complete steps | Required state checks | TP/EP boundaries per step | Result |
| --- | ---: | ---: | ---: | --- |
| 1 | 2 | 26/26 | 977 | PASS exact |
| 3 | 2 | 26/26 | 977 | PASS exact |
| 5 | 2 | 26/26 | 1017 | PASS exact |
| 7 | 2 | 26/26 | 1017 | PASS exact |

All7976 parallel collective boundaries have exact local inputs and input-only reconstructed outputs. Every rank-step passes forward/backward counts, batches, pipeline, pre/post-DP gradients, gradients before optimizer, optimizer state, model weights after optimizer, scheduler before step, optimizer scalars, successful finite update and strict collective consumption. Absolute state error is zero; relative error for zero reference entries is undefined. No tolerance was changed. Raw earlier scalar and batch failures remain retained.

Execution commands and immutable native/cloud paths are recorded verbatim in `qwen_tp2_odd_fake_submission_1114bc.json` and `qwen_tp2_odd_fake_1114bc.json`. Launchers: `/data/ycfeng/tmp/megatron-qwen-tp2-odd-launch-1114bc.py` and `/data/ycfeng/tmp/megatron-qwen-tp2-odd-worker-1114bc.py`. Raw cloud output: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_odd_fake_1114bc/`.

Independent checks: `qwen_tp2_odd_state_integrity_1114be.json` asserts104 state checks and7976 boundaries from the original report. Personal Python API verification command uses `/data/ycfeng/tmp/stepmind-env/bin/python /data/ycfeng/tmp/megatron-ended-owner-check-1114be.py`, initialized according to the StepMind runbook; output `ENDED_OWNER_CHECK 72575 exit 0 hashes 288 ... Succeeded`. `ended_owner_verification_1114be.json` independently verifies creator,NFS,container/image and all288 source hashes; source freeze is released. No GPU job remains from this reader.

Next P3/P4 work must represent optimizer MP scalar communication in the existing trace and simulator, preserve coarse F/B/optimizer durations, and qualify remaining default/formal/overlap measurements. Dense coarse failures remain unchanged; no timing gain is inferred from state equality.
