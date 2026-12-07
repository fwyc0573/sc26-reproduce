# Dense diagnostic resource admission and live B.4 checkpoint

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Closed independent F1, resealed all four unexecuted plans/budgets against the corrected producer and verified real staged readback plus22 regressions. |
| 2026-12-07 | Registered four source-bound Dense diagnostic plans under the existing user resource authorization; recorded live B.4 queue state and actual cloud-input checks. |

## Result and scope

Four Dense preparation allocations are prepared and registered through the unchanged staged-budget schema. Each uses 1 H800, 8 CPU, 128 GB request, the pinned company image, codesign, the local source mount, and the personal cloud subtree. Each executes repetition0 on/on_nvtx, all15 steps, retaining10 measured samples. These are preparation allocations, not formal numerical acceptance.

The four exact prepared plans are `target_dense_preparation_20261207m1denseprep_rank{0,1,2,3}_plan_prepared.json` in this task. Their `plan_path` values point to the distinct final `_plan.json` paths, which remain absent until the existing executor exclusively publishes them. Four `resource_budget_dense_preparation_20261207m1denseprep_rank{0,1,2,3}.json` documents bind their exact canonical plan hashes and all1752 source/input pins. The existing registry contains their SHA256 entries. No registry schema or submission bypass was added.

Each allocation has a105-minute observed-Running cap,16GiB retained-output allocation and no replacement. Maximum planned Dense concurrency is4; all task allocations still share the8-H800 ceiling. Combined Dense caps are420 GPU-minutes,3360 CPU-core-minutes and64GiB. The105-minute value is the existing allocation-v1 operational cap, not a measured runtime upper bound. These diagnostic budgets do not populate the missing formal128-unit bounds. Queue time is excluded by the existing staged watchdog. The watchdog uses the existing rjob_stop.sh for newly submitted diagnostics at their cap; no existing RJob was stopped.

The frozen recipes execute `nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader` before the worker. Exact live job logs will supply GPU identity; the new preparation worker itself has no automatic placement record. Actual creator/NFS/image/terminal identity must still be checked. Prepared recipes were inspected for credential-bearing export/URL patterns and contained none.

## Actual CPU and storage prerequisite checks

Read-only `ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng` verified personal identity and used `timeout60s python3 -` to inspect only the two exact personal cloud JSON paths and four initialization-file stats. No cloud write, recursive scan or full tensor reread occurred.

| Input | Observed result | Verdict |
| --- | --- | --- |
| `target_dense_operands_1115fk/business.json` | 80348bytes; SHA2567a5b35f74f7d5fd016b55cad1af09f6bb35b757638e381b260f58a5cf16cff17; execution_completed=true | PASS, matches original local business |
| `target_dense_qualification_1115fo/qualification.json` | 264537bytes; SHA256a03f4db6da88a5817c45a8d4e2c21cec0d7438298b7d2853e28f207f857b8dff; passed=true,steps15 | PASS, matches original local qualification |
| Initialization ranks0/1 | 20641258927bytes each; mtime_ns equals the qualified record | PASS |
| Initialization ranks2/3 | 20590977109bytes each; mtime_ns equals the qualified record | PASS |

Worker cloud paths start `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`; the read-only SSH view uses `/mnt/ws-jfs/ycfeng/` for the same personal subtree. These cheap identity checks reuse the completed native qualification, and do not independently repeat its numerical content validation.

Preparation command: `CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=<worktree>/tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/dense-preparation-live-20261207/prepare_budgets.py`. It calls actual `prepare_plan`, `check_plan`, `plan_resource_identity` and `_validate_budget_document`, without platform calls. All four plans have1752 matching pins and two actual production command rows. The registry registration/readback additionally called `require_staged_budget` for each rank and verified all48 active B.4 pins unchanged. Both commands exited0.

The executable one-rank continuation is `/data/ycfeng/tmp/dense-preparation-live-20261207/launch.py RANK`. It reads the durable prepared plan and reuses `submit_target_native_timing.execute(...,worker_entry="run_target_dense_preparation.py",release=release_fit)`; personal auth and STEPMIND_BACKEND=rjob follow the runbook. This script is not a new submission implementation. At this checkpoint no Dense diagnostic was submitted.

## Regression and exact environment

Python `/data/ycfeng/envs/megatron-core020-cu130/bin/python`3.12.13, Torch2.11.0+cu130; no conda activation; hidden CUDA. The user-authorized registration exposed a test-fixture assumption that the production registry must remain empty forever. Initial result:13passed/9setupERROR in0.32s at `test_target_timing_budget.py:64`. Replaced that assumption with fixture-local monkeypatching of an empty registry; the actual self-nomination, mutation, accounting, watchdog and refusal tests remain intact.

Final command from the consolidation checkout:

```bash
env TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 CUDA_VISIBLE_DEVICES= SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/unit_tests/profiler:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/megatron-sim-engine:/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest --import-mode=importlib -p no:cacheprovider tests/unit_tests/profiler/test_target_timing_budget.py tests/unit_tests/profiler/test_target_native_reference_identity.py -q --basetemp=/data/ycfeng/tmp/dense-preparation-live-20261207/budget-tests-final > /data/ycfeng/tmp/dense-preparation-live-20261207/budget-tests-final.log 2>&1
```

Expected: exact registered plan admission and all refusal/accounting/native identity cases pass. Actual:22passed in0.23s,exit0,PASS. Existing Dense preparation verification is separately recorded as11 new tests plus479 affected existing tests; these counts are not new GPU observations.

## Live B.4 observation and publication

Commit317b56a22e2b34aa210cb85278a47e442ecadd01 is published on origin/trace-fidelity-cp2-consolidation; git ls-remote matched it. Protected sc26-ae-functional remainsf43a0510bf2468c615f53e0848041f63c1f74748.

RJob exp-1207-131135-374901,UIDf9f7d633-ea90-47ea-9091-2d0b454a8d27,was created at2026-12-07 13:11:35HKT for GPT175B rank0. Personal local Python API confirmed creator=i-fengyicheng,queue=codesign-default,quota=codesign,H800tag,one GPU,32CPU,250Gi serialized memory and pinned imageb7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. NFS source is100.96.128.195:/data/ycfeng:/data/ycfeng.

At2026-12-07 13:19:45HKT it remained Starting,replica exp-1207-131135-374901-cfcd2084 unbound,PodScheduled=False/Unschedulable,with an explicit one-GPU scheduling resource gap. This is queue state,not a business failure or execution success. No worker nvidia-smi,business result or terminal success yet. Launcher session69769 remains alive. The existing admission refuses concurrent submissions while a task GPU job is unbound; retain this job and wait for its binding rather than creating duplicates or bypassing isolation. Remaining fresh B.4 representatives areGPT175B896 andQwen0/224. No stop or automatic retry occurred.

Raw scoped observations are under `/data/ycfeng/tmp/ticket11-fresh-20261207/`, including the exact job/replica snapshots and launch log. B.4 always remains scope=single_gpu_fake_capture_stage_replicated_offline_sim_smoke,formal_timing_fidelity=false.

Numerical verification limits: no new measured native/predicted timing pair exists,so no absolute/relative error or5%/10%PASS is asserted. Tickets09/10/11 remain open;12/MG and Phase C formal are pending.


## Post-review source correction and resealing

Independent F1/P2 was reproduced and fixed before any Dense diagnostic submission. released_fit, admission publication and read_preparation now verify actual capture bytes and each simulator result using the existing hash verifier. The full focused suite passed17 tests in162.14s, including6 newly added mutation nodes; its exact red/green commands and limits are retained in review_2026-12-07_dense_preparation.md. The original479 affected regression passes remain prior evidence; they were not unnecessarily repeated.

The four earlier unexecuted proposals pinned the previous producer and therefore could not authorize the corrected code. All final plan, receipt and local business destinations were confirmed absent. The same resources, workload, no-replacement rule and user authorization were then resealed before first execution. No existing owner, capture or historical measurement was rehashed. The registry now contains only these final four budget digests:

| Rank | Budget SHA256 | Canonical plan SHA256 |
| --- | --- | --- |
| 0 | 077f04026378e3bda9d674d4066d4d03a328fd6ca32cefb5977d739678c1c03b | 9474c8d55bd67f04c162e22c516396a808e4e3fc91f166e7c90b97b93096476a |
| 1 | 9231acf10c32d3a125c5537b500909cf335b636d38779f300986d1f4dfe1c3c8 | 706b914418e3a7dddcbfd286684fb17412c435c415ba36fee230ed83dd433de6 |
| 2 | c97aa00d93c393adda44380db638f125616e355d73194244bec6e59fee9603fa | 2efa8ffd133f06298ae39eca0c9a83c79c7e0e876662bdf15f758ce51036c1a8 |
| 3 | 1d94410b00118afd0d1cd8da895fb91fe6b5bed03c88d0a1e3bd695427e43419 | 1959d7024e89d2a4f57d019fe08c98a4047f5134bc0575797d47f79b42bdc8e0 |

Each plan still contains1752 pins and now binds producer72d7607536fc1bfcdf5b23a230ab6be724a72c4b1888018d8534b920117d74ba. Real check_plan and require_staged_budget passed4/4; the existing active B.4 receipt retained48/48 matching sources. No Dense job was submitted during resealing.

After this correction, the exact regression command in the previous section was rerun with --basetemp=/data/ycfeng/tmp/dense-preparation-live-20261207/budget-tests-after-f1 and stdout/stderr in budget-tests-after-f1.log. Actual result:22 passed in0.36s,exit0,PASS. No native/predicted GPU timing result is claimed.
