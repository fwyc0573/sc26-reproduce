# Qwen EP Routing Counts Replay

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded the actual rank0 EP order failure, minimal dispatcher regression, and strict counts-gather correction. |

The TP2 adapter omitted the EP routing-count gather. Native rank0 step0 group `[0,2]` begins with global ordinal4/group ordinal0: int64 all_gather of32 counts to64 counts. Its next boundary is global ordinal6/group ordinal1: all_to_all with input splits508/516 and output splits508/488. The fake dispatcher called the directly imported gather alias without consuming the first boundary, then strict replay rejected the all_to_all at group ordinal0. This is an adapter coverage defect; it does not establish a compute timer bias.

Actual job `exp-1114-160511-289773` entered one forward and one MoE boundary, with no completed backward. Platform/container Failed, exit1/restart0, creator i-fengyicheng, exact company image and local NFS verified. Owner55127 ended; independent inspection verified288unchanged hashes and released the source freeze. All8RCA query categories completed over08:05–08:08UTC. RJob/replica all-operation audits returned12/1rows, no stop operation and no non-null data. Initiating manual stop actor/reason/time remain UNKNOWN. Error occurred08:06:06UTC; container finished08:06:07UTC and job finished08:06:09UTC. The later system cleanup annotation is not an initiating cause. Selected evidence: `qwen_tp2_rank0_ep_order_failure_rca_1114aa.json`, `ended_owner_verification_1114aa.json`.

## Change and Verification

`replay_parallel_mappings` now patches both the defining gather and the dispatcher's direct alias. It calls the original gather to retain metadata observation, then reconstructs the logical result solely from the checked live local send and native peer sends. Native output identity, per-group order and complete consumption remain strict. During strict replay only, preprocessing temporarily removes the synthetic global routing-count table so the reconstructed result determines receive splits and expert counts; the table restores on success or rejection. TP1 and ordinary fake execution retain their existing paths.

The regression executes production `MoEAlltoAllTokenDispatcher.preprocess` and mapping/autograd method bodies with physical-singleton dependencies on CPU. It covers logical EP members0/2, gather followed by exchange, altered-live-count rejection, ignored synthetic zero counts, and restoration. It is synthetic CPU evidence, separate from the actual native manifests and GPU state.

Host Python `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`,3.12.13; TMPDIR=/data/ycfeng/tmp; worktree trace-fidelity-tp-embedding.

```bash
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_qwen_parallel_mapping_replay.py -k dispatcher_ep_counts
TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_qwen_parallel_mapping_replay.py tests/unit_tests/profiler/test_qwen_parallel_replay.py tests/unit_tests/profiler/test_qwen_complete_replay.py
```

Before correction:2FAIL/3.17s, exact observed per-group order refusal. After correction:35PASS/14.45s; Python3.9 grammar PASS. The first post-edit run had13fixture import failures because the new module parent was absent from the test's isolated module graph; adding its actual parent fixture resolved them without production import changes. Retained log `/data/ycfeng/tmp/megatron-qwen-ep-gather-tests-1114aa.log`.

Company runtime CPU alias qualification and fresh1H800 rank0 complete-state execution are next. No full-state, formal timing, migration or B acceptance PASS is claimed.
