# Initial Investigation Evidence

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded source findings, existing evidence limits, and upstream discovery. |

## Baseline

- Original branch: `sc26-ae-functional`; clean at investigation start.
- Baseline commit: `f43a0510bf2468c615f53e0848041f63c1f74748`.
- Work branch: `trace-fidelity-megatron-upgrade`.
- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`.
- `megatron/core/package_info.py:4` declares `0.7.0rc0`. This establishes the local version string, not exact upstream ancestry.
- No repository/ancestor `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`, or glossary was found in the scoped discovery. The user-supplied instructions govern the task.

## Observed Timing and Execution Behavior

| Observation | Source | Implication to test, not a measured conclusion |
| --- | --- | --- |
| Top-level CMD records CUDA start/stop events, synchronizes at exit, and rounds milliseconds to two decimals. | `megatron/profiler/cmd.py:317`, `:339`, `:369` | Check stream scope, launch gaps, synchronization perturbation, and rounding loss for small operations. |
| Default sub-operation timing uses `perf_counter`, runs the function, then calls `torch.cuda.synchronize`; event timing is an existing alternative. | `megatron/profiler/cmd.py:540`, `:589`; `megatron/training/arguments.py:1877` | Mixed parent/sub-operation timing semantics may affect attribution. The actual error and its direction require measurements. |
| Fake-mode communication sub-operations normally retain metadata and record duration `0.0`; explicitly requested metadata timing takes another existing path. | `megatron/profiler/cmd.py:499`, `:575` | A zero communication duration does not establish that all enclosing elapsed time is pure GPU compute. |
| The scaling path sets fake-rank metadata, executes one physical rank, uses replay activations/gradients, and has its own profiling loop. | `megatron/training/training.py:438`, `:559` | Workload equivalence must be checked as well as timer overhead, especially pipeline inputs and MoE routing. |
| Fake all-reduce returns the input without executing the distributed collective. | `megatron/profiler/comm_utils/interception_comm.py:22` | The logical communication topology differs from physical execution by design. |
| Existing kernel-ground-truth NVTX labels include command identifiers and optional compute/communication phases; boundary synchronization defaults to none. | `megatron/profiler/cmd.py:157`, `:219`; `megatron/training/arguments.py:1900` | Reuse the existing labels where appropriate. Labels alone are not an independent timer oracle. |

## Existing Measurements and Their Limits

`SC26-AE/evidence/INDEX.md:165` explicitly states that its reported values are functional workflow evidence, not accuracy/fidelity results.

| Existing report | Rank-0 simulated step (ms) | Forward sum (ms) | Backward sum (ms) | Optimizer sum (ms) |
| --- | ---: | ---: | ---: | ---: |
| `SC26-AE/evidence/gpt175b/task3_fresh/report.md` | 8276.64 | 1905.12 | 99.24 | 53.61 |
| `SC26-AE/evidence/qwen3_a30b/task3_fresh/report.md` | 3051.24 | 0.32 | 26.29 | 3.62 |

These are existing simulator report fields, not newly measured fake capture totals or real distributed references. Their accounting must be inspected before using them to infer bias. No fake-versus-real relative error has been established.

The GPT Task1 manifest records one physical GPU, eight selected representative ranks, three minimum warmup iterations, and one profile iteration. Its fake topology has 1024 ranks. The Qwen workflow describes 256 fake ranks. These large virtual topologies do not imply that equivalent real allocations have been run or authorized.

## Existing Components to Reuse

- `tests/e2e/test_gpt67b_ddp_slowdown_lightweight.sh`: paired fake capture and four-GPU distributed-reference workflow, with existing runtime assumptions to inspect before execution.
- `tests/e2e/compare_ddp_slowdown_reference.py`: reference matching by backward command, stage/state, and DDP communication alignment. It consumes CMD traces and cannot alone establish absence of CMD measurement bias.
- `megatron-sim-engine/tools/data_prep/slowdown/build_ddp_slowdown_assets.py:281`: Nsight SQLite/CUPTI and NVTX extraction, currently centered on backward windows and slowdown assets.
- `megatron-sim-engine/tools/data_prep/common/megatron_trace_utils.py`: shared trace parsing and alignment.

## Upstream Discovery on 2026-11-12

The web tool returned no usable content for searches and direct opens. Read-only GitHub API queries through Python succeeded. These are observed API results, not a chosen migration target:

```json
{
  "latest_release_source": "https://api.github.com/repos/NVIDIA/Megatron-LM/releases/latest",
  "tag_name": "core_v0.20.0",
  "published_at": "2026-10-29T21:06:49Z",
  "prerelease": false,
  "target_commitish": "685fb8bd970185e9ac3283fe32a5d6667bf4b268",
  "main_source": "https://api.github.com/repos/NVIDIA/Megatron-LM/commits/main",
  "main_sha": "4a9e32695e14b58e171f66048a3cad24adf31674",
  "main_committer_date": "2026-11-12T03:04:49Z",
  "main_subject": "Fix MFSDP v2 parameter gathering for hybrid mHC layers (#8554)"
}
```

Resolve a selected tag to its actual commit and recheck current upstream metadata when the target is agreed. `target_commitish` is not being substituted for tag resolution.

## Runtime and Image Facts

`SC26-AE/setup-gpu.sh:16` fixes Python 3.9.18 / PyTorch 2.1.2 / CUDA 12.1 for the existing Megatron runtime, plus separate Echo dependencies. This is a repository contract; the supplied company image has not been inspected. Its compatibility with the migration target is unknown.

The user supplied registry `hub.i.basemind.com`, repository `mg-echo/megatron-h800`, and no exact tag/digest. Do not infer that the company image tag matches the historical Docker Hub tag. No Docker or GPU platform commands were run.

## Q1 Recommendation and Alternatives Considered

Proposed reference: matched real distributed compute, with independent GPU execution evidence and paired fake-mode runs to distinguish timing perturbation from changed workload semantics. Keep whole-step elapsed time as a separate end-to-end metric. This reuses the existing distributed-reference workflow and NVTX/trace components.

Alternatives rejected for the first question:

- Compare only fake trace totals with fake process wall time: startup, warmup, and capture work differ from the measured compute interval; it cannot establish fidelity to distributed execution.
- Treat existing AE functional success as the real reference: the evidence explicitly disclaims accuracy qualification.
- Use the same CMD timer on both sides as the sole oracle: shared timing behavior can hide common bias.
- Use only kernel-duration sums as whole-step time: this omits waits and schedule effects and can double-count concurrent intervals.

The user may redirect the recommendation. No reference contract is accepted yet.
