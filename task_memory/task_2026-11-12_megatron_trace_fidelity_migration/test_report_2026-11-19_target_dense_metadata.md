# Actual target Dense metadata verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-19 | Recorded actual rank0 metadata/parser admission, independent terminal/source releases, and the first auxiliary reader failure. |

Actual rank0 metadata/parser admission passes. Complete four-rank simulator admission, complete compute attribution, supported overlap and formal accuracy remain pending. The new timing capture reuses accepted original inputs; accepted strict-state collection is not repeated.

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Native input replay | 15 steps,60 PP receives,106 exact collectives | Exact local inputs and reconstructed outputs | PASS |
| Actual raw trace | 100 coarse records and80 PP records | 180 total | PASS |
| Operations | F40,B40,sendF40,recvB40,DP10,optimizer10 | Exact | PASS |
| Existing sub-operation parser | 20 DP/finalization and20 optimizer subops | dp10,shared embedding ep10,mp20; actual participants retained | PASS |
| GPU terminal/source release | Personal creator, correct company image/NFS, exit0,1669 unchanged sources | exp-1119-141407-484522; gpu-h800-0282; Succeeded/container0/restart0/owner0 | PASS |
| CPU terminal/source release | Same identity checks,exit0,6 unchanged sources | exp-1119-143353-978599; cpu-0121; Succeeded/container0/restart0/owner0 | PASS |
| Compute attribution | No unknown activity before acceptance | 370 unknown activities across10 samples;qualified_compute=False | FAIL |
| Complete simulator/formal error | All ranks and explicit5% compute/10%step criteria | Incomplete | PENDING |

Commands:

```bash
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-target-dense-timing-launch-20261119zzat.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-submit-dense-metadata-canonical-20261119zzbk.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-dense-metadata-20261119zzbh.py
"$STEPMIND_PYTHON" -u -B /data/ycfeng/tmp/sc26-release-dense-canonical-20261119zzbm.py
```

Launcher Python3.10.6/brainpp2.8.6. Company worker Python3.12.13/Torch2.11.0+cu130/TE2.20.2/CUDA13/NCCL2.28.9, immutable company image b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. Exact worker commands are retained in submission receipts.

[Canonical evidence](target_dense_metadata_verified_20261119zzbk.json), [GPU release](target_dense_metadata_gpu_release_20261119zzbh.json), [CPU release](target_dense_metadata_canonical_release_20261119zzbm.json). Raw immutable capture remains at /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_fit_20261119zzat_rank0, including rank0/rank0.txt and rank0.nsys-rep (18,992,142 bytes).

First auxiliary CPU exp-1119-143153-677017 failed with AttributeError because it treated existing string sub-operation records as dictionaries. The corrected temporary reader uses existing analysis_sub_ops_list_str and _comm_group_from_trace. Product code and actual GPU outputs were unchanged; no GPU rerun. [Original failure/release](target_dense_metadata_canonical_failure_release_20261119zzbj.json) records container1/owner1 and6 unchanged sources. Local parser smoke on48 retained actual Gloo records passed before the one CPU successor.

Measured active-time medians F15.783343/B53.5499365/optimizer82.5093835ms are diagnostics only. No prediction-versus-native comparison or relative error is claimed. The full native reference still has5100 unknown activities; the Nsight step is perturbed. See [native attribution report](test_report_2026-11-19_target_native_attribution.md).
