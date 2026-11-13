# Qwen Native Off Reference Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Qualified the existing unchanged native off job across both cases and three repetitions. |

## Scope and Acceptance

This run supplies unperturbed native whole-step references for `expert_replicas` and `tensor_parallel`. It does not establish native compute attribution, fake compute accuracy or simulated step accuracy. The original `exp-1113-162740-083100` remains Failed with an unresolved `double free or corruption (fasttop)` abort. GDB did not reproduce or fix that abort; this run uses no GDB and unchanged native sources.

Passing conditions: both cases × three repetitions × eight ranks, five warmup and ten measured complete steps per rank; every step has eight forward operations, eight backward operations, one successful optimizer update and a finite gradient norm. All commands return zero, creator/image/mount/GPU identity and platform/owner terminal status match, and all15 frozen source/input hashes remain unchanged.

## Commands and Environment

Launcher: `/data/ycfeng/tmp/megatron-qwen-native-off-launch-1113e.py`.

Worker entry: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-timing/tests/integration/megatron_fidelity/run_old_qwen_native_controls.py` with `--cases expert_replicas tensor_parallel --warmup-steps 5 --measured-steps 10 --repetitions 3 --modes off`; exact resolved command vectors are in `old_qwen_native_off_controls_1113e.json` and its submission receipt.

Independent qualification:

```bash
timeout 60s python3 /data/ycfeng/tmp/megatron-qwen-native-off-qualify-1113e.py
```

Local Python3.10.6; reused `tests/integration/megatron_fidelity/run_old_dense_native_controls.py:summarize_ranks`. Worker Python3.9.18, PyTorch2.1.2, `/opt/conda/envs/megatron_env/bin/python`, eight NVIDIA H800,64CPU/256GB,codesign. Native source HEAD `a8aa770a88dda16acb1becedab509e1559a02a94`; actual15 source/input identities are recorded in the receipt.

Personal Python inspection, after handbook proxy/auth preflight:

```bash
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python /data/ycfeng/steptron/tests/integration/inspect_stepmind_personal_job.py exp-1113-185812-155245
```

Raw selected platform log: `/data/ycfeng/tmp/exp-1113-185812-155245.log`. All retained business logs/samples: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_native_off_controls_1113e/`.

## Observed Results

| Check | Expected | Actual | Status |
| --- | --- | --- | --- |
| Case/repetition commands |6, all return0 |6, all return0 | PASS |
| Native rank processes |48 complete |48 complete | PASS |
| Complete rank-steps |720 |720 | PASS |
| Measured rank-steps |480 |480 | PASS |
| Per-step work |8F/8B/1successful optimizer, finite norm |All720 steps match | PASS |
| Warmup/measured window |5/10 with correct ordinals |All48 ranks match | PASS |
| Source freeze |15 exact unchanged hashes |15 exact unchanged hashes | PASS |
| Platform/replica/owner |Succeeded/exit0/restart0/normal owner exit |All match, owner11592 ended | PASS |
| Creator/mount/image/GPU |Personal local NFS, pinned image,8H800 |All match | PASS |

RJob `exp-1113-185812-155245`, node `gpu-h800-0080.host.platform.shaipower.com`, creator `i-fengyicheng`, NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`. Image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Container ran10:59:49Z–11:02:57Z on2026-11-13, exited0 without restarts, replica and job Succeeded.

Step reference is the maximum rank wall duration at each measured ordinal, followed by a repetition median and then the median of those three medians. All per-rank medians/minima/maxima are retained in `native_off_reference_qualification_1113e.json`.

| Case | Repetition0 median (ms) | Repetition1 median (ms) | Repetition2 median (ms) | Median (ms) | Repetition median range / median |
| --- | ---: | ---: | ---: | ---: | ---: |
| expert_replicas |336.192016 |371.708831 |340.894070 |340.894070 |10.418725% |
| tensor_parallel |470.655295 |429.164303 |424.081235 |429.164303 |10.852268% |

## Verification Limits

The spread is an observation; its cause has not been established. No extra controls or timing tolerance changes follow automatically. These successful references do not prove that the prior native abort is fixed. No predicted fake/simulator value has yet qualified against these references, so absolute and relative prediction errors remain unmeasured. Native compute comparison, matched local/remote work and optimizer state, three-repetition5% compute/10% step accuracy, migration, overlap, full fake, A-stage and experience skill are still outstanding.
