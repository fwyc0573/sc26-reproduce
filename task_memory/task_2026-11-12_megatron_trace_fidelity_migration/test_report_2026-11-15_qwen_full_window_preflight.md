# Qwen Full-Window CPU Preflight

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Confirmed fullfake Running/runtimeidentity and image-pull startup evidence; work/state result remains pending. |
| 2026-11-15 | Added remaining-window command publications,15source release and actual fullfake submission after native release. |
| 2026-11-15 | Recorded new native initialization comparisons, actual all-rank fake command preparation, independent source release and storage boundary. |

## Scope and expectations

P3/P4 on `trace-fidelity-native-mp-analysis`, source commit `4f1f37b`. Verify that all three completed `expert_replicas` native windows have the same initialized parameters as the prior all-eight-rank fake execution that passed strict two-step state. Generate the current eight-rank/15-step fake commands from actual native inputs. Do not treat this CPU preflight as current fake execution, full reduction readiness, optimizer-state or timing acceptance.

## Commands and environment

```bash
python3 - <<'PY_AST'
import ast
from pathlib import Path
for name in ('worker', 'launch'):
    path = Path('/data/ycfeng/tmp/megatron-qwen-full-window-preflight-' + name + '-1115d.py')
    ast.parse(path.read_text(), feature_version=(3, 9))
PY_AST
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-full-window-preflight-launch-1115d.py --dry-run
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-full-window-preflight-launch-1115d.py
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-full-window-preflight-terminal-1115d.py
```

Personal local launcher: Python3.10.6/brainpp2.8.6, StepMind Python RJobBackend, creator `i-fengyicheng`, codesign, zero GPU/8CPU/64GB. Company worker Python3.9.18. Image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`; expected and actual NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`. The worker was excluded from native GPU node0084.

## Results

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Python3.9 grammar and SDK resources | Both scripts parse;0GPU/8CPU/64000Mi; one valid node exclusion | Matched | PASS |
| Actual native initialization vs retained successful fake |24 rank/repetition pairs; no missing/extra/mismatched parameters |24/24 exact,1332 parameter records | PASS |
| Existing pipeline readiness applicability | Same immutable work SHA;960 tensors; every selected rank has120 complete-step operands; stored sizes/mtimes unchanged | Matched for8ranks/15steps/8microbatches | PASS |
| Existing expert readiness applicability |15 reports,5760 boundaries; original report hashes unchanged | Matched | PASS |
| Actual fake commands |8 unique ranks,TP1/PP2/EP2,15 training/scheduler steps,trace-start1/profile15; one standalone process per rank |8/8 matched | PASS |
| Independent terminal/source check | ActualSucceeded/containerexit0/restart0, creator/image/localNFS;15 hashes unchanged | Matched; owner16089exit0; freeze released | PASS |

RJob `exp-1115-001301-308451` ran on gpu-h800-0099.host.platform.shaipower.com. Business started `2026-11-14T16:13:06Z`, finished `16:13:11Z` (November15,2026 HKT). Full initialization pair records are `qwen_full_window_preflight_1115d.json`. Independent evidence is `ended_owner_verification_1115d.json`; source and actual commands are bound by `qwen_full_window_preflight_submission_1115d.json`. Prepared command SHA256 `998be1feb339ea9bd7b68f77ac713bfdb27c22a8bae7146b76f7b56518a36798` refers to `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_full_window_preflight_1115d/fake_commands.json`.

## Storage and verification limits

A shallow inspection of immediate `megatron*` temporary files found one file exceeding100MiB: `/data/ycfeng/tmp/megatron-initial-shared-1112e.pt`,420480320bytes. It is retained original initialization evidence. Free space was64393838592bytes at16:13:10Z; no new task-owned large local output was created. Cloud tensor inputs and masks remain in the personal task root. No deletion is claimed in this step.

The old fake audits prove historical initialization, not the behavior of the current fake entry after setup. The actual full fake audit must still verify initialized parameters and every later state. Command generation does not read the final ring schedule, which is deliberately still pending the480-payload qualification. No GPU allocation may use these commands until that readiness, source qualification and native8GPU release are established. Initial commands guessed two nonexistent historical filenames; corrected reads used the actual `qwen_two_step_state_1113ak.json` and existing `test_qwen_complete_replay.py`; no tests or workloads were rerun for those naming errors. A broad temporary-file search was interrupted after permission errors and is not used as storage evidence.

Dense forward maximum group-median error7.121256% and default simulator sample error15.589188% remain failures. Current Qwen15-step full fake/state, formal/default timing, overlap, pinned target migration, B/A and final skill delivery remain unfinished.


## Remaining expert command publication and fullfake submission

After all three expert windows qualified, CPU RJob `exp-1115-005204-810320` prepared the remaining sixteen commands (eight per window) by calling the unchanged `run_qwen_expert_receive_probe.py --dry-run`. It reused the completed24 initialization comparisons and each window's960 pipeline/5760 expert/480 reduction readiness. No initialization or operand reconstruction was rerun. Worker Python3.9.18; request0GPU/2CPU/16000Mi, codesign, pinned companyimage and localNFS. Entry/launcher Python3.9grammar and SDK resource serialization passed before submission.

```bash
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-expert-remaining-preflight-launch-1115s.py --dry-run
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-expert-remaining-preflight-launch-1115s.py
timeout 60s ssh shai-ycfeng python3 - < /data/ycfeng/tmp/megatron-qwen-expert-preflight-identities-1115v.py > /data/ycfeng/tmp/megatron-qwen-expert-preflight-identities-1115v.json
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-expert-preflight-terminal-1115v.py
```

Expected: two published preflight/command files, each eight unique native ranks,15 steps and matching native TP/PP/EP/training/scheduler configuration. Actual:2/2 publications and16/16 commands pass. Owner91083 exits0. Independent cloud reads confirm both preflight and command SHA256 identities; personal API verifies Succeeded/container0/restart0/pinnedimage/localNFS/creator and15 unchanged source hashes, then releases this reader. Evidence: `qwen_expert_remaining_preflight_1115s.json`, `qwen_expert_remaining_command_identity_1115v.json`, `ended_owner_verification_1115v.json`. Cloud publications remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_expert_remaining_preflight_1115s/`.

Native six windows completed and independent355-source/allGPU-container release passed in1115m before fullfake1115e submission:

```bash
timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-full-window-fake-launch-1115e.py --dry-run
bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-full-window-fake-launch-1115e.py
```

SDK request8GPU/64CPU/256000Mi with existing RDMA limits matches the approved resources. RJob `exp-1115-005209-040803`, live owner88885, freezes291 sources and records actual native Succeeded/container-end dependency. Initial independent inspection is Starting onnode0071, with creator/localNFS/source hashes verified; runtimeimage remains unverified until container startup. The full fifteen-step current fake initialization/work/state result is pending. The eight-GPU task ceiling remains unchanged. Future large outputs stay at `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_full_window_fake_1115e/`.


## Fullfake runtime identity

The independent startup read now confirms `exp-1115-005209-040803` Running, actual pinned image, restart0 and replica ownership. Live Events include a successful image pull lasting4m2.555s, container creation and startup; this explains the earlier ContainerCreating interval. All eight fake rank logs progress through optimizer steps9–10; this observation is not the final work/state comparison.

Command: `timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh /data/ycfeng/tmp/megatron-qwen-fake-startup-events-1115aa.py`, exit0 after correcting the read-only script to obtain the raw replica object. The original exit1 was `KeyError: metadata` because existing `inspect()` deliberately returns only replica name/status. The correction performs an exact raw object read and checks ownerUID before querying Events. No workload, source manifest, allocation or runtime behavior changed. Selected evidence is `qwen_full_fake_startup_1115aa.json`.

A future two-window expert fake launcher/worker is prepared at `/data/ycfeng/tmp/megatron-qwen-remaining-expert-fake-launch-1115ab.py` and `...-worker-1115ab.py`. It invokes the existing exact-state runner sequentially with the16 CPU-prepared commands, retaining each full cloud report. Python3.9grammar and SDK8GPU/64CPU/256000Mi/RDMA dryrun pass. It is unsubmitted and requires currentfullfake complete PASS, owner0 and independently verified291-source/all-container release. This prepares the next required windows while respecting the8GPU total ceiling; no additional source reader or GPU allocation is created.
