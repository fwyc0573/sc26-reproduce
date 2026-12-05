# Criterion6 CPU preflight review — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Replaced the stale preflight identity with a fresh dual-interpreter plan-only run, recorded current-source pin validation and scratch cleanup, and retained the no-GPU boundary. |
| 2026-12-05 | Compared the earlier CPU preflight outputs and reconciled the candidate schedule with the benchmark loop. |

## Current-source result and scope

**PASS for current local plan identity only; Criterion6 remains FAILED/open.** The Python 3.10.6 and Python 3.12.13 runs below produced byte-identical plan-only output (179,431 bytes; SHA-256 `843c0d92d0ae6de650705ec0e5dab5137c7ee937c4c03e4d964713946e42b413`). All 75 source pins match the current local files. The candidate plan and submission receipt paths are absent. The output was captured in memory; this audit created no plan, receipt or scratch file and contacted no StepMind service.

The plan describes a candidate shape of eight H800 GPUs, 64 CPUs, 256 GiB and `codesign`, with image digest `b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Its cloud directory and resources are candidate metadata only. There are 675 registered waves per mode plus 30 initialization waves per mode, totaling **1,410 wave loops** across `minimal` and `profile`.

No credible worker-runtime upper bound or measured current-run output-storage use is available. The historical RJob creation-to-completion span includes queue time and cannot be used as a worker-runtime bound. The older `h800_1128f` archive contained 51 files and 31,566,616 bytes, but it did not include the current initialization waves and is not a storage upper bound. The earlier measurement remains negative: two warmups incomplete, simultaneity 8/9 cells (one at 6/10), probe/sham qualification 7/48, and matched skew 14/15 (one at 5/10). The 0.39 ms table value remains unmeasured.

## Exact commands and checks

The exact plan-only commands were run from the worktree root:

```bash
python3 /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/submit_cp_p2p_benchmark.py --marker c6_cpu_resume_20261205 --plan-only
/data/ycfeng/envs/megatron-core020-cu130/bin/python /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/submit_cp_p2p_benchmark.py --marker c6_cpu_resume_20261205 --plan-only
```

The first interpreter is Python 3.10.6; the second is Python 3.12.13. The captured outputs were compared as raw bytes, parsed as JSON, and checked by hashing every path in `source_sha256`. The audit also confirmed that `plan_path` and `receipt_path` do not exist. Result: `byte_identical=True`, `source_pins=75/75`, `plan_exists=False`, `receipt_exists=False`.

## Historical snapshot and cleanup

The earlier preflight output hash `30a7bb635c5acc0f88bb7c5ddcbec65e8e56b9d18453a502b7644df67b1934bd` belongs to a prior source snapshot. Its files under `/data/ycfeng/tmp/criterion6_cpu_preflight_20261205/` have since been removed; do not use that hash as current-source evidence. A later source review found the old output no longer represented every current pin, so this fresh run supersedes it.

The two Criterion6 preflight scratch directories were removed after the prior process-use check. That cleanup recorded 717,836 logical bytes and 720,896 allocated bytes released; the second directory path was not retained in the prior task record. The prior open-file/process check found no live references before cleanup; a fresh local scan found no remaining top-level `criterion6*` directories. The 173 removed `codex-implement-*` and `codex-review-*` worktree records contain 1,818,607 logical blob bytes; their Git history remains intact, so this frees checkout files without rewriting repository history. Durable readiness, registered measurement inputs/results and reports remain preserved.

## Decision and limits

This audit verifies only local plan identity and current source pins. It does not establish runtime or storage limits, qualify a 32 MiB transport measurement, or close Criterion6. The user’s 2026-12-03 decision not to prepare another Track A capture/control remains effective. No GPU job, RJob or submission receipt was created. Keep Criterion6 FAILED/open, Criterion9 TODO/open, and the production approval registry empty.
