# Qwen Parallel Window Preparation

## Modification History

| Date | Change |
| --- | --- |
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
