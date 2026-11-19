# Native TP/EP forward/backward metadata verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Verified actual Gloo2 TP/EP calls, target sequence-parallel autograd and parser admission; preserved two environment failures. |

The metadata slice passes. Actual Qwen GPU traces, unequal all-to-all backend fidelity, overlap and the formal 5% compute / 10% step comparisons remain unqualified.

The existing five Torch collective APIs and two cached target mappings aliases are observed inside forward, backward and loss CMD scopes. Actual process-group identity supplies TP versus EP meaning; existing group_ranks supplies participants. Native arguments, tensors, results and work handles remain intact. Classification lives in one API table; no configuration or trace schema changes were introduced.

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Gloo2 real transport | 8 rank/mode/phase cases, 56 native calls, 48 metadata records | All exact | PASS |
| Async all-reduce/list all-gather | Original work object and exact reduced/gathered values | Identity and values exact | PASS |
| All-to-all | Actual unequal input/output split lists retained; exact outputs | Both ranks exact | PASS |
| Target sequence-parallel autograd | Cached all-gather forward, reduce-scatter backward, gradient 2 | Exact | PASS |
| Parser/prediction/matching | 6 records per phase, actual [0,1] participants; bytes 16/16/16/16/24/16 forward or 32 backward | Exact | PASS |
| Native scope restoration | Torch/c10d/cached aliases restored normally and after injected exception; foreign group still executes | Exact | PASS |
| Prior capture/bucket/finalizer/optimizer probes | 8/16/8/4 cases | All passed | PASS |
| Related regressions | All 38 tests | 38 passed in 1.70 s | PASS |
| Independent release | Personal creator/company image/current NFS, Succeeded/container0/restart0/owner0; all 745 hashes unchanged | Exact job exp-1119-142630-809274, cpu-0127 | PASS |

Commands and environment:

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-target-parallel-20261119zzba.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-parallel-20261119zzbc.py
```

The local personal launcher uses Python 3.10.6 / brainpp 2.8.6. Company worker uses `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13, Torch 2.11.0+cu130 and pytest 8.4.1 in the immutable company image. The exact worker commands and per-probe outputs are retained in [business evidence](target_parallel_metadata_verified_20261119zzba.json); [release](target_parallel_metadata_release_20261119zzbc.json) independently checks the 745 sources. Large logs remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_parallel_metadata_20261119zzba` and local launcher log `/data/ycfeng/tmp/sc26-target-parallel-launch-20261119zzba.log`.

Original environment failures remain evidence. Local Gloo initialization failed before transport with `gloo/transport/tcp/device.cc:186: Operation not permitted`; log `/data/ycfeng/tmp/sc26-target-parallel-metadata-20261119zzaw.log`. No capture verdict follows. First company job `exp-1119-142145-801332` failed on cpu-0121 before business startup: OCI StartError / container exit128 / restart0, mounting client tools into the root filesystem failed with `read-only file system`. Platform terminal Failed precedes SDK cleanup; the node filesystem's upstream cause is UNKNOWN. [Failure/release](target_parallel_metadata_failure_release_20261119zzaz.json) preserves the initiating error, exact UID and unchanged 745 hashes. One successor excluded that demonstrated failing node and ran the same product/probe sources without a behavior change.

The parser currently preserves group participants and reduction identity. Retaining all-to-all split sizes in raw metadata does not prove that a backend models unequal exchanges. CPU Gloo does not validate CUDA timing or complete native Qwen scheduling. Do not repeat the accepted 300 strict-state steps to claim this slice's completion.
