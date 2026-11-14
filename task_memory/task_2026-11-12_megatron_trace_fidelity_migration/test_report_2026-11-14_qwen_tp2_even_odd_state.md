# Qwen TP2 Even-Rank State and Odd-Rank Rejection

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Consumed independent all-reduce measurements, all 90 simulations, exact TP2 even-rank state and odd-rank failure RCA. |

`exp-1114-161522-398970` (rank0) completed Succeeded/exit0/restart0;288 hashes released. `exp-1114-162527-073984` (ranks1–7,7H800/32CPU/256GB) ended Failed/container exit1/restart0/owner57836 exit1. All288 hashes remained unchanged and are independently released by `ended_owner_verification_1114ai.json`. Prior one-GPU seven-rank attempt1114ag was rejected by the existing runner GPU check and did not qualify work. Original logs/RCA are preserved; its hashes also released.

PASS for ranks0/2/4/6: two complete deterministic-backward native steps,977TP/EP collectives per step on first PP ranks and the full recorded boundary count on last PP ranks. All13 required state checks PASS per rank-step, including pre/post-DP gradients, optimizer state, model state, scheduler and scalars. Independently verify using `qwen_tp2_rank0_fake_1114ac.json` and `qwen_tp2_remaining_fake_1114ai.json`. This is a deterministic state diagnostic, not formal timing acceptance.

FAIL for ranks1/3/5/7: step0 completes8F/8B/48MoE boundaries, then `clip_grad_norm_fp32` rejects the local MP scalar before replay: `ValueError: Fake local collective input differs from native; replay refused`. Original tracebacks: `/data/ycfeng/tmp/megatron-qwen-tp2-odd-rank-errors-1114am.log`. The physical TP rank0 duplicate filter is a hypothesis only; selection and scalar evidence are required before correction. Do not rerun passed even ranks or weaken equality.

Failure RCA: `/data/ycfeng/tmp/megatron-qwen-tp2-odd-ranks-rca-1114am/` contains exact job/replica UIDs,8 successful query categories, incident window08:25–08:29UTC, and objects. Actual worker traceback establishes application rejection; container exit1 is Error, not OOMKilled. No claim of preemption/eviction/manual stop is supported. Stop annotation `Some critical tasks failed.` at08:27:27UTC follows container finish08:27:25UTC and is cleanup. Missing initiating stop actor/reason remains UNKNOWN; raw empty or returned queries are not proof of complete platform coverage.

Environment: original company image pinned tosha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4, Python3.9.18/Torch2.1.2/NCCL2.18.6. Exact commands and all native input/cloud paths are in `qwen_tp2_remaining_fake_submission_1114ai.json` and `qwen_tp2_remaining_fake_1114ai.json`. CPU prerequisites1114ab/1114af completed before their GPU runs. Next: real optimizer/filter regression, scalar inspection, minimal fix and only odd-rank state verification.
