# Dense Independent Capture Inputs

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded initial preparation failures, signed-zero RCA, successful company CPU publication and independent release. |

The six independent capture partitions need each pipeline stage's initial shared embedding. The original serial capture wrote those files into a shared cache. The immutable native publication contains240pipeline payloads and no initial embedding file. Each independent worker must receive the same native initial values before model execution.

`tests/integration/megatron_fidelity/prepare_dense_partition_inputs.py` now publishes two initial weights and relative links to240existing pipeline payloads in a new personal cloud directory. It changes only the prepared commands' existing `--native-replay-directory` argument. Original native inputs and original running fake sources remain intact. Worker scratch and caches remain worker-local.

## Initial failures and RCA

1114dk: `exp-1114-185253-902369`, owner8869, Failed/containerexit1/restart0. The output directory was already used for CPU logs, so preparation failed with `FileExistsError` before copying weights. Original log: `/data/ycfeng/tmp/megatron-dense-partition-preparation-1114dm.log`. Independent release: `ended_owner_verification_1114dm.json`.

1114dn: `exp-1114-185626-237299`, owner9427, Failed/containerexit1/restart0 on node0099. After separating log and artifact directories, preparation rejected cached shared-weight storage. Original traceback: `/data/ycfeng/tmp/megatron-dense-partition-preparation-1114dn.log`, `ValueError: Cached shared weight storage differs from native`. Startup source checks completed, so the unused fixture's temporary edit did not cause this failure. The fixture was restored to its submitted hash, but endpoint equality cannot establish continuous immutability. Independent release: `ended_owner_verification_1114do.json`.

Read-only CPU analysis of both source cached tensors found126negativezeros in each. Shapes `[51328,4096]`, dtype`torch.float16`, serialized size420480320bytes. Original raw tensor SHA256 is`1ca19fb1cf5181dff2342d47829dd94ffd424af133c1651fed5ec61cf453eff1`; normalized tensor SHA256 is`89453583e6cd2ea8129fa0cf39d8000dc8c0859c7cb33b66ac0d905637b6a109`. Native audits have the latter hash for both normalized and raw storage. Zero-only normalization produces the exact full native raw hash. Evidence: `dense_shared_initial_storage_1114dp.json`. This analysis used remote `/usr/bin/python3`, Torch2.5.1+cu124,8CPUthreads,60stimeout, and only task-owned personal cloud inputs.

The preparer reuses the existing audit normalization, records source and published tensor/file hashes and changed zero counts, and requires the published raw tensor hash to equal native storage. It preserves all nonzero values and source files. It does not alter production initialization, numerical replay checks, compute durations or tolerances.

Both failure collectors completed exact-object/creator/node, live/historical Events, incident-log and existing DeepScan reads. Both all-operation audit queries returned `ReadTimeout`; these are failed queries, not empty results. Raw directories: `/data/ycfeng/tmp/megatron-rca-exp-1114-185253-902369/` and `/data/ycfeng/tmp/megatron-rca-exp-1114-185626-237299/`. Positive initiating evidence is the preparation traceback and containerexit1. No initiating external stop actor/reason/request time is established; those fields remain UNKNOWN. Launcher cleanup followed workload failure.

## Company CPU verification

**PASS**: `exp-1114-191325-832765`, owner81234,0GPU/8CPU/32GB/codesign, prescribed company image digest. Python3.9.18. Exact launcher and worker: `/data/ycfeng/tmp/megatron-dense-partition-inputs-launch-1114dq.py` and `/data/ycfeng/tmp/megatron-dense-partition-inputs-worker-1114dq.py`. Local invocation: `bash /data/ycfeng/tmp/megatron-personal-python-current.sh /data/ycfeng/tmp/megatron-dense-partition-inputs-launch-1114dq.py`; that wrapper performs runbook personal auth and selects Python3.10.6/brainpp2.8.6 for the launcher. Exact preparation, initializer and partition commands are retained in `dense_partition_inputs_cpu_1114dq.json` and `dense_partition_inputs_1114dq.json`.

Expected and observed:

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Initial shared weights | Both first-stage ranks; exact native tensor values/storage |2files; normalized/rawSHA match native | PASS |
| Published pipeline links | All240original payloads; relative symlink identity and size retained |240links | PASS |
| Actual posterior initializer | Exact loaded weight and one optimizer reload per rank |2exactweights;1reload each | PASS |
| Revised capture partitions |6CLI invocations,2commands each;12unique rank/repetition identities | All6partitions preserve required identities | PASS |
| CMD-only simulation selection | Complete requestedmode/rank/repetition; refuse invalid/missing inputs; retain durations |18testsPASS0.22s | PASS |
| Python3.9 grammar | New preparer and launcher/worker parse |3filesPASS | PASS |
| Terminal and source release | Succeeded/ownerexit0/containerexit0/restart0; exact image/localNFS/creator; unchanged sources |438hashes unchanged, independentrelease1114dr | PASS |

Local related command: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/performance/test_dense_step_comparison.py tests/unit_tests/performance/test_dense_step_preparation.py tests/unit_tests/performance/test_dense_simulation_modes.py`, Python3.12.13,18PASS0.52s. Initial selector baseline5FAIL/13PASS is retained from the previous step. Company checks are the same18checks under the target image'sPython3.9.18.

Published inputs: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_partition_inputs_1114dq/native_pipeline_replay`; `READY.json` and complete hashes are in its parent. New prepared plan: `dense_subop_formal_prepared_1114dq.json`. Independent terminal evidence: `ended_owner_verification_1114dr.json`.

These are CPU/input qualifications. No new GPU compute/native-step accuracy is established. Full corrected120measuredsamples, coarse phase/native comparisons, default backend, overlap, fixed-target migration and B/A acceptance remain pending.
