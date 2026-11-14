# Independent Dense All-Reduce Experiment

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Consumed independent all-reduce measurements, all 90 simulations, exact TP2 even-rank state and odd-rank failure RCA. |

The two-H800 job `exp-1114-161915-139244` completed Succeeded, container/owner exit0, restart0. Personal creator, local NFS source, company image and five unchanged source hashes are independently recorded in `ended_owner_verification_1114ae.json`. CPU prerequisite `1114ad` completed before GPU submission. Runtime: Python3.9.18, Torch2.1.2, NCCL2.18.6, H800 driver570.124.06. The launcher and worker commands are retained in `dense_allreduce_submission_1114ae.json` and `/data/ycfeng/tmp/megatron-dense-allreduce-{launch,worker}-1114ae.py`.

Measurement command: `measure_dense_allreduce.py --cases dense_allreduce_cases_1114ad.json --warmup-steps 5 --measured-steps 10 --repetitions 3 --output-directory /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_allreduce_1114ae`. Both ranks retain all45 samples per payload. A synchronized independent collective reduces arrival waits but event spans still include launch costs; endpoint checks do not validate every output element. This experiment is independent of model timing and does not establish formal compute acceptance.

| Payload bytes | Original backend ms | Measured median ms |
| --- | ---: | ---: |
| 6881411072 | 65.47 | 42.245935440 |
| 6864650240 | 65.31 | 42.053262711 |
| 420478976 | 3.78 | 2.698144078 |

The existing selector uses `mixed_comm` for the configured same-node group. The isolated wrapper changes only the three corresponding size points in that selected table and checks the backend consumes them; no core table, compute value, topology or metadata is changed. The first attempt1114ak failed on a relative measurement path in a fresh cwd. The corrected path uses `.resolve()`; its new90-case directory1114al completed exit0. Original error remains in `/data/ycfeng/tmp/megatron-dense-measured-allreduce-matrix-1114ak.log`.

Exact90-case commands are in `dense_step_comparison_measured_allreduce_1114al.json`; launch: `/data/ycfeng/tmp/megatron-dense-measured-allreduce-matrix-1114al.log`. Simulator Python3.12.13 at `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`. Independent integrity command: `python3 /data/ycfeng/tmp/megatron-dense-measured-integrity-1114an.py` (Python3.10.6). PASS:90/90 cases,360rank-steps,7200 compute durations and4320 communication metadata entries unchanged. Exactly720 DP/embedding durations changed;3600 other communication durations unchanged. This count includes every retained compute record, beyond just outer F/B/optimizer. Source/result provenance and all checks are in `dense_measured_allreduce_integrity_1114an.json`.

| Mode | Repetition | Predicted median ms | Actual median ms | Absolute error ms | Relative error % | Samples >10% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| event_on | 0 | 323.355000 | 302.472951 | 20.882049 | 6.903774 | 4/10 |
| event_on | 1 | 302.930000 | 304.567497 | 1.637497 | 0.537647 | 0/10 |
| event_on | 2 | 301.480000 | 297.405431 | 4.074569 | 1.370039 | 0/10 |
| event_on_nvtx | 0 | 489.710000 | 302.472951 | 187.237049 | 61.902080 | 10/10 |
| event_on_nvtx | 1 | 478.225000 | 304.567497 | 173.657503 | 57.017740 | 10/10 |
| event_on_nvtx | 2 | 472.015000 | 297.405431 | 174.609569 | 58.710955 | 10/10 |
| active_on_nvtx | 0 | 232.805000 | 302.472951 | 69.667951 | 23.032787 | 10/10 |
| active_on_nvtx | 1 | 232.815000 | 304.567497 | 71.752497 | 23.558816 | 10/10 |
| active_on_nvtx | 2 | 232.795000 | 297.405431 | 64.610431 | 21.724698 | 10/10 |

Formal step result: **FAIL**. CMD-only has4 first-repetition samples above10% (maximum47.886814%); all samples are retained. NVTX-event and GPU-active alternatives both fail and remain independent diagnostic quantities. The overall CMD-only0.151104% median cannot compensate for failed samples/components. The default backend and missing optimizer scalar communication remain P3 work. Full migrated acceptance is unfinished.
