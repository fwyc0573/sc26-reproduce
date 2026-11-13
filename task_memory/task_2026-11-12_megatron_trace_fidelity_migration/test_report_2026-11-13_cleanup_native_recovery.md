# Task Artifact Cleanup and Native Report Recovery

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded authorized cleanup, recovered native compute and ENOSPC failure evidence, and the remaining-only launch. |

## Scope and environment

The user authorized removal of task-created large and smoke artifacts. Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`, source `c533908`. This cleanup does not change capture behavior or establish timing accuracy.

Local Python3.10.6 performed bounded directory scans and cleanup. StepMind uses `/data/ycfeng/tmp/stepmind-env/bin/python`, Python3.10.6 / brainpp2.8.6 and personal `i-fengyicheng` authentication. Worker runtime remains Python3.9.18 in the pinned company Megatron image.

## Checks and results

| Check | Expected | Observed | Result |
| --- | --- | --- | --- |
| Ownership and active use | Delete only task-created, regenerable files without a live consumer | Eight explicit paths in `cleanup_1113c.json`; no matching live command; no target runtime symlink or `.pth` dependency on cache paths | PASS |
| Removal and space | Selected paths absent; installed hardlinks preserved | 4,600,176,640 reclaimable file bytes; filesystem free increased 4,602,769,408 bytes during removal | PASS |
| Earlier disk recovery | Do not attribute preexisting free space to cleanup | 120,704,086,016 free bytes at initial inventory; deletion began with 122,308,567,040 free bytes | PASS |
| Original evidence retention | Preserve native formal inputs, profiler sources, target runtime/source and scripts | Required cloud directories retained; no cloud deletion; large intermediate analyzer JSON alone removed | PASS |
| Native result recovery | Parse completed and qualified cloud report | 191,617 bytes restored; execution_completed=True and qualified_compute=True for all3repetitions | PASS |
| Failure RCA | Identify workload failure before platform cleanup | ENOSPC while creating local report, container exit1/restart0 at17:52:28Z; RJob Failed at17:52:30Z | PASS, audit limits below |
| Remaining-only launch | Reuse native evidence; submit fake1GPU then comparison0GPU | AST Python3.9 and dry-run pass; actual fake job exp-1113-093713-924416 Running on gpu-h800-0301 | PASS for launch, workload pending |
| Post-cleanup target runtime | Existing imports remain usable | Original CPU probe exceeded50seconds; subsequent scoped inspection imported all7modules in22.27seconds and exited0 | PASS for imports; original timeout retained |

UV cache had7,576,371,200 allocated bytes, but6,554,931,200 belonged to inodes also linked outside the cache. These installed runtime bytes were retained. Reclaimed file blocks are4.284GiB; observed filesystem delta is4.287GiB. Shared filesystem changes and directory metadata mean the latter is not an exact attribution metric. The initial113GiB-scale disk recovery preceded this cleanup.

`megatron-initial-shared-1112e.pt` remains because it is original signed-zero initialization evidence. Existing smoke test source files remain part of the repository; no source deletion was required to reclaim the redundant artifacts.

## Commands and retained evidence

- Inventory: `timeout 55s prlimit --as=32212254720 python3 -` using `Path.iterdir`, task-name selection and `os.walk(..., followlinks=False)`. Per-file `st_blocks`, device/inode, link count and occurrences distinguish reclaimable blocks from installed hardlinks.
- Cleanup used `Path.unlink()` for the four selected individual temporary files and `shutil.rmtree()` for the selected cache directories as listed in `cleanup_1113c.json`. Every path was asserted to be an existing non-symlink direct child of `/data/ycfeng/tmp`; absence was verified after removal. The manifest records exact paths and reasons.
- Recovery: read-only `ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'cat /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_native_scoped_1113b/native_compute.json'`; parsed before exclusive local creation of `old_dense_native_scoped_compute_1113b.json`.
- RCA: `timeout 55s bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1113-014609-660166 --replica exp-1113-014609-660166-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-12T17:51:00Z --end 2026-11-12T17:54:00Z --timeout 12 --output /data/ycfeng/tmp/megatron-native-report-enospc-rca-1113c`. Exit1 means two query failures, not a new workload failure.
- Dry-run and launch: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-fidelity-remaining.py --dry-run`, then the same command without `--dry-run`. Local launcher session63909 must stay alive. Receipt: `old_dense_fidelity_continuation_1113c.json`; log: `/data/ycfeng/tmp/megatron-dense-fidelity-remaining-1113c.log`.
- Exact-job status: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-remaining-read.py`; creator/codesign/image/localNFS verified. Source mount is100.96.128.195 at the worktree path.

Post-cleanup import log: `/data/ycfeng/tmp/megatron-target-post-cleanup-import.log`. Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`. The bounded diagnostic enabled `faulthandler.dump_traceback_later(25)`, prepended the pinned source, and imported torch, transformer_engine, megatron.core, GPT, experts, training arguments and training. Installed NVIDIA library directories and NVRTC/CURAND/CUDNN paths matched the existing qualified runtime recipe. All imports completed before the25second dump; process exit0. The earlier full probe timeout is not evidence of a missing dependency or damaged runtime, and its cause was not established.

## Recovered native compute

Independent GPU active-time medians in milliseconds, formed per complete step, within run, then across three runs:

| Rank | Total | Forward | Backward | Optimizer |
| --- | ---: | ---: | ---: | ---: |
| 0 | 167.523414 | 20.638433 | 58.245410 | 88.633183 |
| 1 | 167.627303 | 20.651590 | 58.322692 | 88.663959 |
| 2 | 167.754436 | 22.309541 | 57.418669 | 88.056129 |
| 3 | 168.047577 | 22.363203 | 57.600205 | 88.072588 |

All measured samples have zero unknown activities, unclassified compute and orphan correlations. Columns aggregate independently; phase medians need not sum to total. Native unperturbed step is302.472950891ms; Nsight/NVTX wall is488.423701376ms, +61.476819642%. The profiled wall is not the simulator denominator. No matched fake prediction or absolute/relative accuracy error is available yet.

## Limits and next acceptance

The collector obtained Events, exact objects,11incident log rows and a successful existing-DeepScan query with0flows. Both all-operation audit queries timed out after12seconds. Their missing actor/reason/time fields remain UNKNOWN. The direct ENOSPC traceback and exit chronology establish the local write failure; later critical-task cleanup does not establish an initiating manual stop.

Formal fake48captures/24exports, per-rank5%compute,10%simulator-step, Qwen/overlap, migration, full fake regressions and A remain unfinished. The current run uses1H800 and the existing15-step strict native inputs; no native GPU/profile repetition was submitted.

## Prepared next comparison (actual execution pending)

`tests/integration/megatron_fidelity/prepare_old_dense_simulation.py` prepares separate raw event and active-time inputs while preserving each complete measured sample, all4ranks and each repetition. It uses the existing launch analyzer and `convert_trace`; it does not modify running captures or the simulator. This prevents averaging operations before constructing a complete simulated step.

Executed checks: `python3 tests/integration/megatron_fidelity/prepare_old_dense_simulation.py --help` exited0; `ast.parse(source, feature_version=(3, 9))` passed. These settle syntax/import compatibility only. Actual input projection and numerical correctness remain pending the48formal captures. The existing simulator integration result is not substituted for that pending validation.
