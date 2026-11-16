## Modification History

| Date | Change |
| --- | --- |
| 2026-11-17 | Recorded native completion, CPU launcher failure RCA and receipt regression. |

# Target Qwen native completion and CPU receipt repair

P5b native CUDA publication PASS for both selected cases. CPU launcher path regression PASS after one-line repair. Actual CPU operand qualification and strict fake/state/timing remain pending.

## Native observed completion

`exp-1117-003755-085426` / owner49081 exited0. Independent personal API script `/data/ycfeng/tmp/megatron-qwen-terminal-1117v.py` checks creator, image, local NFS,8H800, node0175, Succeeded/container0/restart0 and1668 exact source hashes. `/data/ycfeng/tmp/megatron-target-qwen-cloud-1117v.py` independently checks canonical cloud business SHA256, both case manifests and original cloud tensor identities. Canonical value: `24c3d1e93878aff5c5695dbe9b0dd9485c9fb51af453e056c57716881e7c0904`.

Both cases contain120 complete rank-steps (8ranks×15steps), each8F/8B/1finalization/1optimizer, finite updates and zero skipped/NaN steps. expert_replicas/tensor_parallel respectively contain5760/5760 MoE records,960/960 pipeline operands,2356/8236 reductions and34560/65880 TP/EP records. Native deterministic backward modes are True for every rank and graph scope is train_step. This settles the preceding native compiled-backward failure; it does not settle fake equivalence or compute accuracy.

## Exact CPU launcher failures

- expert_replicas `exp-1117-011302-647321`, source1676 unchanged.
- tensor_parallel `exp-1117-011302-770447`, source1675 unchanged.
- Both created2026-11-17 01:13:02 HKT (2026-11-16T17:13:02Z), ownerexit1. Callback writes a relative task receipt after chdir to /data/ycfeng, raising FileNotFoundError; finally attempts the same invalid write. Previous tool output observed SDK Job Stop afterward.
- Independent script `/data/ycfeng/tmp/megatron-qwen-cpu-terminal-1117w.py`, invoked through `timeout60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh -u -B <script>` (actual command separates timeout value), confirms both Stopped/finish17:13:03Z/stopped-by=i-fengyicheng, correct local NFS and no replicas. Source freezes released before editing launcher.
- First full raw launcher logs were not saved; preserved failure provenance is the previous execution-tool traceback/handoff. The CPU regression below independently reproduces the same exact path failure; it is not relabeled as the original raw log.

## RCA query coverage

The skill's collector requires an existing replica. A one-off copy `/data/ycfeng/tmp/megatron-cpu-no-replica-rca-1117x.py` uses the same personal exact-object, HTTP, pagination and redaction methods, limiting reads to these two no-replica incidents. Command: `timeout 60s bash /data/ycfeng/tmp/megatron-task-personal-python-1114eu.sh -u -B /data/ycfeng/tmp/megatron-cpu-no-replica-rca-1117x.py <exact-job> --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-11-16T17:12:45Z --end 2026-11-16T17:13:20Z --timeout 15 --output <new-output-directory>`. Outputs `/data/ycfeng/tmp/megatron-cpu-{expert,tp}-rca-1117x`.

Each collector exit1: live/historical exact Events and existing DeepScan all succeed with zero rows and full returned pagination; all-operation RJob audit fails ReadTimeout15s. No automatic retry, stop or DeepScan creation. Stop-request time and platform explicit reason are UNKNOWN; finish time is not request time. No worker node/container/OOM/preemption claim is made. Initiating application error is evidenced by the launcher and CPU reproduction, followed by SDK cleanup. Selected exact returned query records: `target_qwen_operand_launcher_rca_1117x.json`.

## Receipt regression

Interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13, pytest; no conda/GPU. Command `PYTHONDONTWRITEBYTECODE=1 <python> -m pytest -q tests/unit_tests/profiler/test_target_qwen_operand_submission.py --basetemp=/data/ycfeng/tmp/megatron-operand-launch-red-1117y`, log `/data/ycfeng/tmp/megatron-operand-launch-red-1117y.log`. Expected reproduce callback/finally FileNotFoundError: actual2FAIL in0.16s, both invalid relative receipt paths, expected red.

Minimal repair resolves only submission_report before cwd changes, following the native submitter's existing pattern. Same command with basetemp `megatron-operand-launch-green-1117z`, log same-prefix `.log`: expected two paths PASS; actual2PASS in0.82s. Stub submission invokes the actual launcher callback after actual chdir, proving persistence, terminal recording and restoration; injected platform RuntimeError is propagated. It does not allocate CPU workers or qualify real operands. Existing admission/Gloo proofs are not repeated.

Timing predicted/actual/error is not applicable to CPU receipt repair. Formal5%compute/10%simulated-step acceptance remains unchanged and unverified here.

Personal SDK dry-run of repaired submitter: exact flags/resources/worker recipe saved in `target_qwen_operand_sdk_1117aa.json`; exit0,0GPU/16CPU/64GB/one replica. This does not execute the callback; the fault-injection regression above covers it.
