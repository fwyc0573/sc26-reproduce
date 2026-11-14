# Qwen Parallel Window Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Verified all TP2 window2 comparisons/source release; all three complete input windows are ready. |
| 2026-11-15 | Verified all TP2 window1 input comparisons, fixed scalar trees, commands and independent19-source release. |
| 2026-11-15 | Submitted the two remaining expert windows after verified GPU release; prepared the three TP2 windows without allocating GPUs. |
| 2026-11-15 | Recorded complete TP2window0 qualification, four cloud report identities and independent19source release. |
| 2026-11-15 | Added completed-nativewindow2 CPUsubmission and actual pipeline960; laterqualification remains active. |
| 2026-11-15 | Recorded reusable CPU entry, prepared source/resource checks and actual window1pipeline qualification; later stages remain active. |

## Purpose and scope

`tests/integration/megatron_fidelity/prepare_qwen_parallel_window.py` runs the existing pipeline, parallel and optimizer qualifiers for a single completed native TP2 window, then prepares the existing fake CLI. Window identity, step count, rank count and topology come from the native report. The entry avoids copying a fixed-window worker for each repetition; it changes no native capture, replay arithmetic, comparison schema, core interface or tolerance. Existing window0qualification continues unchanged.

## Exact execution

```bash
python3 tests/integration/megatron_fidelity/prepare_qwen_parallel_window.py --help
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-window1-launch-1115k.py --dry-run
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-window1-launch-1115k.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-current-readers-1115n.py
```

The exact entry argv is `work_command` in `qwen_tp2_window1_submission_1115k.json`: nativeTP2repetition1 SHA256 `09cdb8e2ab0bc654f87ba89c5728ab53f79ea00c33ed88aec8dd473c1c587ea0`, cloud output `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_window1_ready_1115k`, futurefake output `qwen_tp2_window1_fake_1115l`, threads8. Local launcher Python3.10.6/StepMindPythonRJobBackend; workerPython3.9.18. Request0GPU/8CPU/64GB/codesign, pinned companyimage/localNFS; nativeGPU node0084 excluded with one valid field requirement.

## Observations

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Grammar and CLI | Entry/worker/launcher parse asPython3.9; actualentry--help succeeds |3grammarchecks andCLI completed | PASS |
| SDK resources |0GPU/8CPU/64000Mi; pinnedimage and singletonnodeexclusion | Matched serializedresources | PASS |
| Pre-submission native source | Completedwindow1 with8ranks; all355nativereaderhashes unchanged | Matched beforeCPUsubmission | PASS |
| Actual pipeline | Same immutable workSHA, complete960tensors |960PASS, reportSHAd73e3d2d7b4c4fbc76932b116ac974da32460192b543a32f2404d7014852b156 | PASS |
| Current source/runtime | Actualcreator/localNFS/Running/image/restart0,19frozenhashes unchanged | Matched incurrent_readers_1115n.json | PASS |
| Parallel/optimizer/commands | Every15step/8rankoperand exact andpreparedCLI agrees withnative | Parallelrunning; laterstagesnotexecuted | PENDING |

RJob `exp-1115-003722-446717`, owner1160 remainsalive, node0178. No source freeze is released. Native92247 remains8H800Running with355 unchangedhashes; TP2windows0/1 arecomplete andwindow2inprogress. OtherCPU12/19hashreaders andmalformedCPU443hashreader arealso unchanged. TaskGPUcommitment remains8.

The firstcurrent-readers inspection exited1 when it assumed a Starting containeralreadyhad runtimeimageID. A separateAPIread showedContainerCreating,emptyimageID,correctconfiguredpinneddigest andrestart0. The correctedread-onlyinspection recordsruntimeimage asunverifiedwhilewaiting andrequiresactualdigestonceRunning; itthenverifiedRunning/exactimage. No workload was resubmitted and no training/runtimefallback was introduced.

## Limits

The actualpipeline check validates the new entry's nativewindow/source/argv path andfirstqualification. Completeparallel/optimizer qualification andCPUcommandpublication remainpending; thisisnotfullinputreadiness, currentfakework/state ortimingPASS. Sourcefreezes remainactive. Newtensorsandfullreportsstayinthepersonalcloudvolume; measuredlocalfree208782036992bytes, withoutnewdeletionorclaimaboutthecauseofthefree-spaceincrease.


## Window2 continuation

The completed native TP2window2 has work SHA256 `ed0fe33871b80c343629361458f1d85c03b78144cc230c0441418a856932787a`. The unchanged retained entry is selected by `/data/ycfeng/tmp/megatron-qwen-tp2-window2-worker-1115q.py`; only the launcher input/output paths and window identity change. This launcher requires the actual native Succeeded/container-end/355source release that has now passed, rather than the earlier Running-native prerequisite.

```bash
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-window2-launch-1115q.py --dry-run
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-window2-launch-1115q.py
```

Worker/launcher Python3.9grammar and actual SDK0GPU/8CPU/64000Mi/19source serialization pass. New CPU RJob `exp-1115-005209-382147`, live owner33982, is Running with19 unchanged sources, verifiedcreator/pinnedimage/localNFS/restart0. Actual business entry passes immutable native window guards and pipeline960, then enters parallel qualification. Optimizer, fake command publication and terminal/source release remain pending. Exact argv is retained in `qwen_tp2_window2_submission_1115q.json`; cloud output `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_window2_ready_1115q/`.

Earlier window0parallel qualification now completes; optimizer/CLI continue. Window1parallel continues. None of these partial CPU stages establishes fullfake state or timing acceptance. No production source or threshold changed. Current shallow storage inspection retains the required420480320-byte initialweight as the only top-level tasktemporary file over100MiB; observedlocalfree206621286400bytes, no deletion claimed.


## Complete TP2 window0 readiness

CPU `exp-1115-001915-051477` completes all three qualifiers and fake command publication. Owner8666 was consumed with exit0. Company Python3.9.18;0GPU/8CPU/64000Mi, codesign, actualnode0298, pinnedimage and localNFS. The exact three qualifier commands and logs remain in `qwen_tp2_window0_ready_1115g.json`; no native or historical GPU work was rerun.

```bash
timeout 60s ssh shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-qwen-tp2-window0-identities-1115ad.py > /data/ycfeng/tmp/megatron-qwen-tp2-window0-identities-1115ad.json
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-window0-terminal-1115ad.py
```

Both commands exit0. The scoped remote read limits address space to30GiB and verifies complete published comparisons without repeating tensor reconstruction. Evidence: `qwen_tp2_window0_identity_1115ad.json`, `ended_owner_verification_1115ad.json`.

| Requirement | Expected | Actual | Result |
| --- | --- | --- | --- |
| Pipeline | All8ranks/15steps/8microbatches |960 tensors | PASS |
| Parallel | Every recorded original send independently reconstructs native output |119640/119640 exact;120 unique rank-steps | PASS |
| Parallel kinds | Required TP/EP collective kinds and conserved total |2520 all_reduce,41760 all_gather,29280 reduce_scatter,46080 all_to_all | PASS |
| Optimizer | Every native payload and fixed scalar tree qualified across15steps |480 payloads; each fixed tree exact at all15steps | PASS |
| Published commands | Eight unique ranks,15steps, matched native configuration |8/8 commands | PASS |
| Cloud/source/terminal | All published hashes match; actual terminal/container/image/NFS/creator/source |4/4 cloud identities;Succeeded/container0/restart0/19source hashes | PASS |

Native work SHA256 `9e68dc4871b14260b0d0c6d6f52cbd555dca2553b2e24ae583c0e4fde3714c64` matches every qualifier. Only this19-source reader is released. Full qualification and commands remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_window0_ready_1115g/`; large119640-comparison report is referenced by hash and is not duplicated locally. Current TP2fake state and timing remain pending; windows1/2 continue CPU parallel qualification. A supported fixed scalar tree is arithmetic evidence, not identification of physical NCCL.


## Three-window GPU execution preparation

`/data/ycfeng/tmp/megatron-qwen-tp2-full-fake-worker-1115ag.py` will run the existing exact-state CLI for all three qualified TP2 windows sequentially. It verifies the frozen source and published report hashes and checks that the current generated commands exactly equal CPU-published commands. The launcher requires each CPU owner0/independent release and the remaining expert job's actual PASS/source/container release before submission. It has no submission receipt and has allocated no GPU.

```bash
python3 -c 'import ast; from pathlib import Path; [ast.parse(Path(p).read_text(), feature_version=(3,9)) for p in ["/data/ycfeng/tmp/megatron-qwen-tp2-full-fake-worker-1115ag.py", "/data/ycfeng/tmp/megatron-qwen-tp2-full-fake-launch-1115ag.py"]]'
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-full-fake-launch-1115ag.py --dry-run
```

Both grammar checks and actual SDK dry-run exit0. Serialized resources are8GPU/64CPU/256000Mi, `mellanox.com/mlnx_rdma:1`, `rdma/mlnx_shared:8`, with the pinned company image. This is command/resource preparation only. Actual TP2 GPU work/state and all timing criteria remain pending. Window1 parallel has completed; optimizer/CLI remain pending. Window2 parallel is active.


## Complete TP2 window1 readiness

Owner1160 returned0; exact job `exp-1115-003722-446717` and its replica/container are Succeeded/exit0/restart0. Actual creator, pinned image, local NFS and19 unchanged source hashes pass independent verification. The retained entry ran unchanged on native work SHA256 `09cdb8e2ab0bc654f87ba89c5728ab53f79ea00c33ed88aec8dd473c1c587ea0`.

```bash
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng python3 - 1 < /data/ycfeng/tmp/megatron-qwen-tp2-identity-1115ai.py > /data/ycfeng/tmp/megatron-qwen-tp2-window1-identity-1115ai.json
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-terminal-1115ai.py 1
```

Both commands exit0. The independent cloud read limits address space to30GiB and checks existing published results without rereading/reconstructing operand tensors. Pipeline960, parallel119640/119640 exact comparisons across120 unique rank-steps, optimizer480 and8/8 published commands all PASS. Parallel operation counts are2520 all_reduce,41760 all_gather,29280 reduce_scatter,46080 all_to_all. Both MP groups[0,1,4,5] and[2,3,6,7] use a fixed exact tree `(((1+2)+3)+0)` for all15steps. This establishes arithmetic equality for captured inputs; physical NCCL identification and timing remain unqualified.

All four report hashes match the CPU publication. Full28,980,379-byte parallel report remains `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_window1_ready_1115k/parallel_ready.json`. Selected identity is `qwen_tp2_window1_identity_1115ai.json`; independent terminal/source evidence is `ended_owner_verification_1115ai_window1.json`. Only the window1 reader is released; TP2window2 optimizer is still active. Current TP2 work/state and all5%/10% timing acceptance remain pending.


## Complete TP2 window2 readiness

Owner33982 returned0. Native work SHA256 is `ed0fe33871b80c343629361458f1d85c03b78144cc230c0441418a856932787a`. Unchanged CPU entry/worker Python3.9.18 complete all three qualifiers and8rank/15step command publication.

```bash
timeout 60s ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng python3 - 2 < /data/ycfeng/tmp/megatron-qwen-tp2-identity-1115ai.py > /data/ycfeng/tmp/megatron-qwen-tp2-window2-identity-1115ai.json
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-tp2-terminal-1115ai.py 2
```

Both independent commands exit0. Pipeline960, parallel119640/119640 exact comparisons across120 rank-steps, optimizer480 and8/8 commands all PASS. Counts are2520 all_reduce,41760 all_gather,29280 reduce_scatter and46080 all_to_all. Both MP groups' fixed `(((1+2)+3)+0)` tree is exact across15steps. All four cloud hashes match. Actual job/replica Succeeded/containerexit0/restart0, pinnedimage/localNFS/creator and19unchanged sources pass; only this reader is released. Full reports remain `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_tp2_window2_ready_1115q/`. Local selected evidence: `qwen_tp2_window2_identity_1115ai.json`, `ended_owner_verification_1115ai_window2.json`.

All three windows now pass input qualification:2880 pipeline tensors,358920 parallel comparisons and1440 optimizer payloads. Current GPU work/state remains separate, recorded in `test_report_2026-11-15_qwen_tp2_full_fake_state.md`. No formal5%/10% timing or physical NCCL identification is claimed from CPU arithmetic.
