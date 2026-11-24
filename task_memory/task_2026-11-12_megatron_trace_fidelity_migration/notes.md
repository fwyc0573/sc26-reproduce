# Initial Investigation Evidence

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded source findings, existing evidence limits, and upstream discovery. |
| 2026-11-12 | Resolved the stable tag, compared it with current main, and checked both declared runtime requirements for Q2. |
| 2026-11-12 | Recorded Q2 acceptance and inspected existing model implementations and evidence for Q3. |
| 2026-11-12 | Recorded Q3 acceptance and inspected model-size/reference options for Q4. |
| 2026-11-12 | Recorded Q4's B-before-A sequence and verified parallel-group layouts to prepare the B-stage GPU ceiling decision. |
| 2026-11-12 | Recorded Q5's accepted eight-H800 ceiling and inspected existing compute/step comparisons for Q6. |
| 2026-11-12 | Recorded Q6 acceptance and investigated fake microbatch accounting, replay, routing, and the company image. |
| 2026-11-12 | Reproduced inactive-trace synchronization with CPU mocks; verified image build declarations and slowdown artifact provenance differences. |

## Baseline

- Original branch: `sc26-ae-functional`; clean at investigation start.
- Baseline commit: `f43a0510bf2468c615f53e0848041f63c1f74748`.
- Work branch: `trace-fidelity-megatron-upgrade`.
- Worktree: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`.
- `megatron/core/package_info.py:4-7` declares `0.7.0rc0`. This establishes the local version string, not exact upstream ancestry.
- No repository/ancestor `AGENTS.md`, `CLAUDE.md`, `CONTEXT.md`, or glossary was found in the scoped discovery. The user-supplied instructions govern the task.

## Observed Timing and Execution Behavior

| Observation | Source | Implication to test, not a measured conclusion |
| --- | --- | --- |
| Top-level CMD records CUDA start/stop events, synchronizes at exit, and rounds milliseconds to two decimals. | `megatron/profiler/cmd.py::CMD.__enter__`, `CMD.__exit__` | Check stream scope, launch gaps, synchronization perturbation, and rounding loss for small operations. |
| Default sub-operation timing uses `perf_counter`, runs the function, then calls `torch.cuda.synchronize`; event timing is an existing alternative. | `megatron/profiler/cmd.py::CMD.get_trace_decorator`; `megatron/training/arguments.py:1877` | Mixed parent/sub-operation timing semantics may affect attribution. The actual error and its direction require measurements. |
| Fake-mode communication sub-operations normally retain metadata and record duration `0.0`; explicitly requested metadata timing takes another existing path. | `megatron/profiler/cmd.py::CMD._is_scaling_metadata_only_comm`, `CMD.get_trace_decorator` | A zero communication duration does not establish that all enclosing elapsed time is pure GPU compute. |
| The scaling path sets fake-rank metadata, executes one physical rank, uses replay activations/gradients, and has its own profiling loop. | `megatron/training/training.py:410`, `:522` | Workload equivalence must be checked as well as timer overhead, especially pipeline inputs and MoE routing. |
| Fake all-reduce returns the input without executing the distributed collective. | `megatron/profiler/comm_utils/interception_comm.py:22` | The logical communication topology differs from physical execution by design. |
| Existing kernel-ground-truth NVTX labels include command identifiers and optional compute/communication phases; boundary synchronization defaults to none. | `megatron/profiler/cmd.py::CMD._is_kernel_ground_truth_enabled`, `CMD._build_kernel_ground_truth_nvtx_label`; `megatron/training/arguments.py:1922-1925` | Reuse the existing labels where appropriate. Labels alone are not an independent timer oracle. |

## Existing Measurements and Their Limits

`SC26-AE/evidence/INDEX.md:183-185` explicitly states that its reported values are functional workflow evidence, not accuracy/fidelity results.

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

The follow-up tag API query resolved `core_v0.20.0` directly to a commit object at `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. This separately verifies the tag rather than substituting `target_commitish` for tag resolution. The repeated release/main queries returned the same identities. Compact primary-source query evidence is retained in `upstream_metadata.json`.

## Runtime and Image Facts

`SC26-AE/setup-gpu.sh:22-28` fixes Python 3.9.18 / PyTorch 2.1.2 / CUDA 12.1 for the existing Megatron runtime, plus separate Echo dependencies. This is a repository contract. Subsequent image-config inspection below verifies matching build declarations, but runtime execution and compatibility with the migration target remain unverified.

The user initially supplied the registry/repository without a tag. Later scoped manifest inspection below resolves the existing tag and digest. No GPU platform operation or Docker pull/build/push has occurred.

## Q1 Recommendation and Alternatives Considered

Proposed reference: matched real distributed compute, with independent GPU execution evidence and paired fake-mode runs to distinguish timing perturbation from changed workload semantics. Keep whole-step elapsed time as a separate end-to-end metric. This reuses the existing distributed-reference workflow and NVTX/trace components.

Alternatives rejected for the first question:

- Compare only fake trace totals with fake process wall time: startup, warmup, and capture work differ from the measured compute interval; it cannot establish fidelity to distributed execution.
- Treat existing AE functional success as the real reference: the evidence explicitly disclaims accuracy qualification.
- Use the same CMD timer on both sides as the sole oracle: shared timing behavior can hide common bias.
- Use only kernel-duration sums as whole-step time: this omits waits and schedule effects and can double-count concurrent intervals.

The user accepted this reference contract with “采纳，继续”. The accepted three comparisons are recorded in `requirements.md`. Aggregation, thresholds, workloads, and resources still need decisions.

## Q2: Migration Target Evidence

Both candidates are exact, reproducible source snapshots; neither requires following a moving branch during experiments.

| Candidate | Observed identity | Scope relevant to this task |
| --- | --- | --- |
| Latest published stable release | `core_v0.20.0`, published `2026-10-29T21:06:49Z`, resolved commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` | Gives a named release boundary for porting existing capture/simulation behavior. |
| Current development branch | `4a9e32695e14b58e171f66048a3cad24adf31674`, commit time `2026-11-12T03:04:49Z`; source declares `0.21.0` | Includes additional changes to expert communication/recomputation, training configuration, and Transformer Engine integration. The version string does not mean a stable 0.21.0 release exists. |

The official compare API reports divergent histories: 350 main-only commits and 11 release-only commits. Its returned commit list has 250 entries, so the following are examples from a partial list, not an exhaustive compatibility audit:

- `da2c0ec614d9bb7bdfc16c833ee6568f64f73af9`: EP all-to-all overlap activation recomputation per layer segment (`#6429`).
- `e4eb89b3bb3bb55c31606ee9d672038e17caa2a0`: SchedulerConfig migration in training (`#8211`).
- `45b68f914cf15eae6eaa40117fe94cd6a3972d4c`: Transformer Engine grouped-MLP flag/API changes (`#8184`).

Both pinned `pyproject.toml` files declare `requires-python = ">=3.12"` and `torch>=2.6.0`. The existing repository runtime contract declares Python 3.9.18 and PyTorch 2.1.2. Therefore the old declared environment does not satisfy either candidate's package requirements. This does not establish the complete contents of the user-supplied company image; it may contain additional environments. Actual runtime selection remains a later interview/investigation item.

**Accepted in Q2:** the user chose A, latest stable `core_v0.20.0`, resolved commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, fixed during the task. The recommendation was based on migrating existing capture/simulation behavior without an established requirement for a main-only feature. New runtime validation remains necessary.

**Alternatives eliminated:** tracking a moving main during measurement would change the baseline while attributing errors; implementing both targets would add a compatibility matrix not requested. A main snapshot is a legitimate alternative and is not treated as inherently untestable. Publication status alone does not prove either candidate's correctness.

Sources and exact query endpoints are in `upstream_metadata.json`; raw comparison and source-file captures are in `/data/ycfeng/tmp/megatron_trace_fidelity_migration_20261112`.

## Q3: Required Model Families

This decision selects the model families that must pass acceptance. Model sizes, full model versus diagnostic configurations, topology, and GPU resources remain later decisions.

| Existing family or workflow | Inspected anchor | Observed scope and limit |
| --- | --- | --- |
| Dense GPT distributed reference | `tests/e2e/test_gpt67b_ddp_slowdown_lightweight.sh:18-33` | Existing four-GPU configuration, PP=2 / TP=1 / DP=2, 32 layers, hidden size 4096, sequence length 256, FP16; paired fake/real paths. Source existence does not prove current runtime success. |
| GPT-175B functional AE | `SC26-AE/lib/task1_trace.sh:96`; `SC26-AE/evidence/gpt175b/task1/artifact_manifest.json` | BF16, 1024 logical ranks, PP=8 / TP=8 / DP=16, eight representative ranks captured on one physical GPU. Existing evidence is functional, not full distributed accuracy. |
| Qwen3 MoE | `examples/pretrain_qwen3_30b_a3b_moe.sh:79`; `SC26-AE/evidence/qwen3_a30b/task1/artifact_manifest.json` | Existing full/smoke parameter sets and distributed/scaling paths; full uses 48 layers, 128 experts, top-k 8. AE evidence uses 256 logical ranks, PP=8 / TP=8 / DP=4 / EP=4, with 32 representatives on one physical GPU. |
| DeepSeek-V3 with MLA and shared experts | `examples/pretrain_deepseek_v3_moe.sh:77`, `:303`, `:312`; `megatron/core/transformer/transformer_config.py:104`; `megatron/core/transformer/moe/shared_experts.py` | Existing full/smoke parameter sets, low-rank attention configuration, and shared-expert implementation. These exercise paths beyond the other two model families. Runtime fidelity is unverified in this task. |
| Simplified DeepSeek proxy | `examples/pretrain_deepseek_v3_proxy_moe.sh:52` | Explicitly replaces MLA with MHA in its proxy profile. It cannot alone establish coverage of the actual MLA/shared-expert path. |

The Qwen full script sets `NUM_QUERY_GROUPS=8` and explains this as a TP=8 scaling workload choice. At this stage, “Qwen3” identifies the repository workload family; no equivalence to an external canonical checkpoint/configuration has been verified or promised. A future configuration decision must state whether it preserves these parameters or requires a separate named-model configuration.

**Recommended Q3 option A:** include dense GPT, Qwen3 MoE, and existing DeepSeek-V3 MLA/shared-expert paths in mandatory measurement/migration acceptance. This covers three distinct existing computation paths and reuses their current entry points. It increases the number of model configurations and routing/attention behaviors to verify; resource size is not decided by this option.

**Viable Q3 option B:** make GPT and Qwen3 mandatory, matching the two archived functional AE workflows. DeepSeek remains outside the task's acceptance claims. This narrows required runtime verification but leaves its additional attention/shared-expert paths unqualified after migration; source existence must not be presented as support evidence.

**Eliminated alternatives:** dense-only coverage omits the existing MoE workflow; substituting the DeepSeek proxy for its MLA path would claim coverage of operations it does not execute; requiring every model newly supported upstream would expand beyond migration of this branch's existing capability. Exact full-scale model allocations are deferred until model scope is known rather than mixed into Q3.

**Q3 outcome:** the user chose B. Mandatory acceptance covers dense GPT and Qwen3 MoE; DeepSeek is outside the task's acceptance claims. The earlier recommendation above is retained as interview evidence, not current scope.

## Q4: Model Size and Real-Reference Scope

| Existing configuration | Source | What it supports as an investigation starting point |
| --- | --- | --- |
| GPT 6.7B configuration: 32 layers, hidden size 4096 | `examples/update_pretrain_gpt.sh:123`; `tests/e2e/test_gpt67b_ddp_slowdown_lightweight.sh:24-28` | An existing smaller dense configuration with paired fake/real entry points for early RCA. |
| GPT-175B configuration: 96 layers, hidden size 12288, sequence length 2048 | `SC26-AE/lib/task1_trace.sh:96`; `examples/update_pretrain_gpt.sh:115` | Existing full dense workload whose larger kernel shapes and schedule may need separate final validation. |
| Qwen smoke: 12 layers, hidden size 1024, 32 experts, top-k 4 | `examples/pretrain_qwen3_30b_a3b_moe.sh:93` | Existing smaller MoE configuration for early routing/communication diagnosis. |
| Qwen full: 48 layers, hidden size 2048, 128 experts, top-k 8 | `examples/pretrain_qwen3_30b_a3b_moe.sh:79`; `SC26-AE/lib/task1_trace.sh:115` | Existing full repository workload, with sequence length 256 in AE. This name does not certify canonical model equivalence. |

Existing GPT-175B capture uses 1024 logical ranks and records a maximum allocated-memory value of 55651.19 MB for one physical capture GPU. Qwen uses 256 logical ranks and records 3165.5 MB. These are manifest observations from fake capture, not proof that real multi-GPU runs or the new runtime fit memory. The user-stated cluster capacity is 128 GPUs; current available quota has not been inspected. Reproducing the exact 1024/256-rank topology as a real allocation cannot be assumed within that stated capacity.

**Recommended Q4 option A:** use existing smaller configurations for early RCA, then require matched real/fake accuracy acceptance at the existing GPT-175B and Qwen full model dimensions. Choose feasible parallel layouts within the eventual approved resources and generate both sides for those same layouts. This validates full-model compute and scheduling behavior at the tested layouts, not the original 1024/256-rank layouts. It requires more memory/resources and measured fit checks; no job allocation is authorized or guaranteed by this proposal.

**Viable Q4 option B:** establish real/fake accuracy only on the smaller GPT 6.7B and Qwen smoke configurations, and run the existing full-model fake workflows as functional regressions. This reduces the required real-reference resource footprint but leaves full-model timing accuracy unverified. Small-model results cannot be extrapolated into a claim that the large models meet the same error bounds.

**Eliminated alternatives:** requiring the original 1024/256-rank physical topology contradicts the stated 128-GPU capacity unless resources change; full-model fake-only tests without any real reference contradict Q1; tiny-only dense checks do not cover the selected MoE family. The strongest smaller-resource option therefore keeps both families and explicit limits on full-size claims.

Configuration equivalence needs field-level checks: `MODEL_SIZE=70` currently means 64 layers/64 heads in `examples/update_pretrain_gpt.sh:114` but 80 layers/80 heads in `examples/realistic_run_gpt.sh:68`. This is a static example of why a shared model label is not a sufficient comparison contract. No GPT-70B work is proposed and no unrelated fix was made.

**Q4 outcome:** the user chose “先b再a（因为资源限制）”. First complete the smaller-model real/fake accuracy and full-model fake functional milestone, including migration; afterward complete full-model real/fake accuracy with feasible resources. This modifies the order, not the final model-size goal. Existing large logical topologies remain functional workloads rather than implicitly approved real allocations. The B-stage GPU ceiling is still unknown.

## Q5: B-Stage GPU Resource Ceiling

This decision concerns the maximum GPUs allocated concurrently across this task's B-stage jobs, not a requirement to allocate the ceiling for every run. It does not set a GPU-hour budget or approve a concrete launch matrix.

Observed source constraints:

- `megatron/core/parallel_state.py:430` computes DP as `world_size / (TP * PP * CP)` and requires DP divisible by EP. EP shares ranks with DP.
- `megatron/profiler/parallel_group_manager.py:89` applies the same world-size and EP divisibility checks to fake groups.
- `megatron/core/parallel_state.py:685` exposes expert replica groups with `get_ranks('dp', independent_ep=True)`; each group has `DP / EP` ranks.
- `megatron/training/training.py:1053-1057` passes these groups to DDP. `megatron/core/distributed/distributed_data_parallel.py:199-203` allocates separate gradient buffers for expert parameters. A singleton expert replica group cannot demonstrate cross-rank expert-gradient synchronization.
- `tests/e2e/test_gpt67b_ddp_slowdown_lightweight.sh:18` fixes a four-GPU reference at TP=1/PP=2/DP=2. Its device-ID defaults must be set to the allocated worker devices before execution.
- `examples/pretrain_qwen3_30b_a3b_moe.sh:66` exposes GPU count and TP/PP/EP through environment variables, with defaults 8/1/4/2. Its real and fake batch-size calculations depend on the selected layout. Freeze matching batch and fake topology fields explicitly for each eventual paired experiment.

The following layouts passed CPU-only checks through the existing `sim_initialize_model_parallel`; real/sim rank-generator ASTs also matched. All rows use CP=1. Only the first two are existing defaults; the others are resource candidates, not approved experiment configurations.

| Candidate | GPUs | TP | PP | DP | EP | Expert replica group size | Coverage implication |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Existing GPT reference | 4 | 1 | 2 | 2 | 1 | 2 | Existing dense pipeline/data-parallel reference. |
| Existing Qwen default | 8 | 1 | 4 | 2 | 2 | 1 | Pipeline and expert exchange, but no cross-rank expert-gradient synchronization. |
| Qwen four-GPU pipeline case | 4 | 1 | 2 | 2 | 2 | 1 | Pipeline and expert exchange; expert replica group remains singleton. |
| Qwen four-GPU expert-replica case | 4 | 1 | 1 | 4 | 2 | 2 | Expert exchange and expert-gradient synchronization; no pipeline communication. |
| Qwen eight-GPU combined case | 8 | 1 | 2 | 4 | 2 | 2 | Pipeline, expert exchange, and expert-gradient synchronization can coexist. |
| Qwen eight-GPU tensor/pipeline case | 8 | 2 | 2 | 2 | 2 | 1 | Tensor, pipeline, and expert exchange can coexist; expert replica group is singleton. |

**Recommended ceiling: eight H800 GPUs concurrently.** Retain the existing four-GPU dense reference and allow the combined Qwen case; request fewer GPUs for single-GPU capture or smaller cases. This makes the combined Qwen communication behavior testable without requiring a multi-node allocation. It is not a claim that the default eight-GPU script covers every path or that all listed cases are necessary.

**Viable lower-resource ceiling: four H800 GPUs concurrently.** Keep the existing dense reference and divide Qwen coverage across pipeline and expert-replica layouts. Each real/fake pair must match its own configuration. This lowers peak allocation but cannot qualify their simultaneous interaction in the same Qwen execution. Runtime and GPU-hour differences are unmeasured.

**Eliminated candidates:** one/two GPUs do not retain the existing four-GPU dense reference and would require a different comparison layout; sixteen or more can combine further parallel dimensions but are not necessary for the current B-stage proposal under the stated resource constraint. These are proposal choices, not hardware capability claims.

The extra check that could have changed the recommendation was whether four GPUs could also exercise cross-rank expert-gradient synchronization. They can with PP=1, so four GPUs remained a legitimate option; do not claim eight is the minimum for all MoE validation. No quota, image runtime, memory fit, or actual communication was tested. The code-backed group check and its exact command are recorded in the initial investigation test report.

**Q5 outcome:** the user answered “a”, accepting at most eight H800 GPUs concurrently across all B-stage jobs, with smaller allocations where sufficient. This ceiling is a recorded user decision; it does not establish available quota, a GPU-hour budget, A-stage resources, or the complete experiment matrix.

## Q6: Numerical Accuracy Targets

Further scoped discovery found existing compute-analysis tools beyond the DDP workflow identified initially. Reuse these components where their measured quantities fit the final contract; their current defaults are not the contract.

| Inspected component | Observed behavior | Relevance and limit |
| --- | --- | --- |
| `tests/performance/compare_qwen_nsys_compute_only.py:318` | Default error threshold is 5%; compares forward/backward/optimizer, supports rank totals and repeated-run summaries. | Concrete existing compute target and reporting machinery; does not prove any current workload passes. |
| Same file, `:329-338`, `:361-363`, `:246` | Distributed samples default to trimmed mean, scaling samples to median; kernel scope defaults to shared names; rank total sums already-reduced rows. | Complete-step totals require matched samples and actual occurrence counts. Shared-only results and sums of reduced rows cannot alone qualify all computation. Existing `--kernel-scope=all` is available. |
| `tests/performance/analyze_nsys_cmd_kernel_breakdown.py:371` | Emits per-command wall time, kernel sums, all-stream unions, primary-stream unions, phase windows, and stream counts. | Reusable independent GPU execution evidence. Its `classify_kernel_name` currently identifies communication by `nccl` in a name; remaining communication-side kernels and phase attribution need inspection. |
| `tests/performance/compare_qwen_trace_comp.py:179`, `:436` | Defaults to 5%, derives compute by subtracting communication sub-operation durations, and exposes communication scaling factors. | Useful reported-timer diagnostic. Overlapping intervals cannot be treated as additive without evidence; arbitrary communication scaling is outside the accepted RCA approach. |
| `tests/e2e/compare_ddp_slowdown_reference.py:167`, `:314` | Compares a selected backward command and DDP launch/finish/wait fields. Nsight path is recorded but not used to derive those durations; main returns success after report writing. | Existing DDP report is not a full-step accuracy gate or an independent compute oracle. |
| `megatron-sim-engine/tests/performance/p2p_alignment_suite.py:84` | Defaults to a maximum 10% error criterion for P2P calibration/closure. | An existing communication-specific threshold, not a repository-wide end-to-end contract. |

Two CPU-only synthetic checks using the existing Qwen comparison functions confirmed why a total or shared-only metric cannot stand alone:

1. With distributed compute 100 ms (90 ms shared, 10 ms distributed-only) and scaling compute 90 ms, shared-only comparison reports 0% while all compute differs by 10%.
2. With two components of 10/5 ms in the reference and 9/6 ms in the prediction, the rank-total summary passes at 0%, while component errors are 10% and 20%.

These are constructed accounting examples, not measured Megatron discrepancies. Exact commands and output are in the investigation test report.

**Common proposed acceptance structure:** apply error bounds separately to each required case and representative rank, using matched measurement intervals. Gate both total compute and its forward/backward/optimizer totals to prevent cancellation. Compare simulated whole-step time against the real whole-step reference separately. Report absolute milliseconds and `abs(predicted - actual) / abs(actual)` for nonzero references; relative error is undefined at zero. Missing required work, incomplete kernel coverage, unmatched configurations, or unresolved measurement uncertainty cannot count as a timing pass. Stable repeat aggregation and the exact compute-time accounting remain to be finalized before execution.

**Recommended option A:** total compute and each forward/backward/optimizer total at most 5% relative error; end-to-end step at most 10%. The 5% compute bound reuses the existing compute tools' target. The 10% step bound is a proposed engineering target for the combined compute, communication, scheduling, and overlap result, not a measured guarantee or an automatic consequence of the P2P threshold. This gives capture fidelity a stricter target while bounding the complete simulation.

**Viable option B:** keep the same 5% compute requirements and require end-to-end step at most 5%. This demands closer combined agreement from the existing communication/slowdown/scheduling paths. It may require additional in-scope diagnosis and measurements; no GPU-hour estimate is justified before a baseline. It is a stricter target, not known to be feasible from the current evidence.

Both options reuse existing analysis and preserve RCA obligations for every failed dimension. Neither authorizes rescaling results, filtering away missing compute, loosening bounds after a failure, or calling a noisy/unqualified reference a pass. The final agreed targets will gate corrected/migrated results; baseline failures are evidence to diagnose rather than a reason to conceal the original measurements.

**Eliminated candidates:** a total-only or cross-rank-median-only pass can hide the demonstrated component/rank discrepancies; shared-kernel-only acceptance can omit real work; applying P2P's 10% directly to all compute changes the existing compute target without a task-specific reason; a 1% target lacks repeatability evidence at this stage. The extra lookup before this proposal was the existing Qwen kernel-based comparator and its defaults; this avoided designing a duplicate analyzer or mistaking the DDP backward report for whole-step validation. Q6 was subsequently accepted with “a”: 5% total/phase compute and 10% whole-step error. This is an accepted target, not a measured result.


## Q6 Follow-up: Measurement Controls and Prerequisites

- **Observed control defect:** `CMD.__enter__/__exit__` use `simu_start/current_iter`, but do not check `args.do_trace`; `set_current_cmd` always installs the command, and `get_trace_decorator` checks only its presence. The real loop sets `simu_start=True` unconditionally (`training.py:1746`); `do_trace` gates final file writing at `:1834`. The fake loop likewise enables tracing and unconditionally writes its file. Thus the advertised off setting is not an instrumentation-off reference.
- **CPU reproduction:** executing unchanged CMD against mocked CUDA calls gave identical counts with `do_trace=True/False`: two CUDA events, two event records, two global synchronizations, one parent trace, and one sub-operation. With `simu_start=False`, the parent stopped timing but its decorator still performed one global synchronization and left current CMD installed. This establishes control flow, not measured GPU overhead; details/counts are in the test report and `cmd_trace_control_check.json`.
- **Microbatch semantics:** the fake loop calls one F/B and optimizer per iteration; real `train_step` passes `get_num_microbatches()` to its schedule. `sim_forward_step` divides last-stage loss by literal 2, whereas the real schedule divides by actual microbatch count. Existing dense reference has four microbatches per real step. Fake caches encode rank/iteration, not actual step/microbatch. Equivalent shapes cannot qualify gradient accumulation, optimizer execution, or routing.
- **Input-path correction:** active fake forward calls `sim_get_batch`; at TP rank0 it uses the dataset iterator. `first_or_last_stage_fake_get_batch` is a separate inactive alternative here. Fake TP ranks above0 synthesize broadcast inputs, and missing pipeline activations/gradients can synthesize tensors. Qualification must inspect the active path.
- **Qwen routing:** for EP>1, both real/fake configure `pre_fixed_routing_results`. `MoELayer.forward` uses its precomputed expert indices and recomputes scores from current logits, bypassing normal top-k selection. Fake dispatcher preprocess additionally substitutes precomputed token counts. The branch-real reference is controlled routing, including profile `default`; success there alone cannot qualify ordinary model routing after migration.
- **Image:** existing `v1.2-ae` manifest/config SHA256 verified. Config history declares Python3.9.18/PyTorch2.1.2/CUDA12.1; env declares CUDA12.1.1. Initial blob request returned401; standard Bearer challenge/read-token flow then succeeded. No credential/token printed or retained. No daemon repair or pull is needed for RJob image selection. These are build declarations, not runtime tests; see `image_metadata.json`.
- **Input assets:** lightweight dense script's GPT2 files are absent. Full GPT/Qwen already support MockGPTDataset/NullTokenizer, and archived full task1 manifests set `mock_data=true`. Shared mock inputs are a viable declared diagnostic workload, without claiming equivalence to the unavailable GPT2-data run.
- **Slowdown assets:** local dataset/model exist, but both differ in SHA256/size from archived shared-task2 files; scaler absent. Do not attach the archive's scaler to the unrelated local model. Recover a matching pair, or regenerate/qualify one through existing training before overlap acceptance. Initial overlap-off compute measurement is independent. No scaler/model/capture implementation changed.
