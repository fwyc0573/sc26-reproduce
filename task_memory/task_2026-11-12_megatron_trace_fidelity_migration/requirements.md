# Megatron Trace Fidelity and Version Migration

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded the original request, worktree instruction, and unresolved interview decisions. |
| 2026-11-12 | Recorded the user's acceptance of Q1: real distributed compute as the reference and separate step-time comparison. |
| 2026-11-12 | Recorded Q2 choice A: pin the latest stable release core_v0.20.0; separated model-family selection from model size and topology decisions. |
| 2026-11-12 | Recorded Q3 choice B: mandatory dense GPT and Qwen3 MoE only; prepared the full-size real-reference decision. |
| 2026-11-12 | Recorded Q4: complete the smaller-resource B stage before full-model real-reference stage A; retain both in final scope. |
| 2026-11-12 | Recorded Q5 choice A: at most eight H800 GPUs concurrently across all B-stage jobs, with smaller allocations when sufficient. |

## [Original Request]

```text
$grill-with-docs 这是一个new task.
已有实现：
当前branch实现了对一个 fixed的旧版本megatron的e2e模拟。该模拟器的整体思路是：hajack megatron的关键代码部分，记录代表rank的耗时等信息并记录绕过通信（通过override实际通信操作的gpu数量为1，只记录哪些通信操作被launch），将记录的op最终放到sim engine下，配合comm backend进行e2e模拟。还搭配了overlap slowdown。

当前task的核心目标：
- 重新思考和检查当前已有hijack的插桩方案实际测量记录的ops是否存在不合理的偏差（根据evidence），是否需要改进已有方案？你需要详细比较当前hajack（fake mode下）记录的op compute总耗时和实际耗时的差异，并rca，再优化
- 我希望将当前方案中当前固定的megatron版本 迁移到当前最新版本的megatron，并完成测试验证。在该迁移的过程中并形成一套experience主导的skills，用于指导后续类似的版本升级迁移。

已有信息：
过去任务的镜像已经存放在公司的镜像仓库中，无需从dockerhub拉取，只要在启动rjob时指定即可：
docker push hub.i.basemind.com/mg-echo/REPOSITORY[:TAG]
mg-echo/megatron-h800
```

The explicitly supplied `grill-with-docs` skill calls for using `grilling` and `domain-modeling`. Its supplied location is `/data/ycfeng/codex-home/skills/grill-with-docs/SKILL.md`.

## [Original Request] Follow-up

```text
ps：开设新的worktree branch进行优化和操作，及时commit
```

## [Original Request] Q1 Answer

```text
采纳，继续
```

The answer accepts the proposed actual-time reference and its three comparisons:

1. Compare fake mode with and without timing instrumentation to isolate instrumentation perturbation.
2. Compare fake computation with the corresponding rank's computation in matched real distributed training.
3. Compare simulated end-to-end step time with real end-to-end step time separately.

Keep the same model/workload configuration and measurement interval when comparing corresponding ranks. Separate computation from communication, waits, and whole-step elapsed time in the analysis. Exact metric aggregation, tolerances, model/topology coverage, and resources remain to be finalized.

## [Original Request] Q2 Answer

```text
a
```

The answer selects option A, the latest stable release identified during the interview:

- Upstream repository: NVIDIA/Megatron-LM.
- Release tag: `core_v0.20.0`.
- Resolved commit: `685fb8bd970185e9ac3283fe32a5d6667bf4b268`.
- Keep this target fixed during the task; do not automatically follow later upstream changes.
- This chooses the source target. It does not finalize workload coverage, new runtime selection, or GPU resource scope.

## [Original Request] Q3 Answer

```text
b
```

The answer selects option B:

- Dense GPT and Qwen3 MoE must pass the agreed measurement and migration acceptance.
- DeepSeek-V3 is outside this task's acceptance claims; neither its MLA path nor its proxy is a required validation workload.
- This does not authorize deleting unrelated DeepSeek code or changing its behavior for unrelated reasons.
- Exact model sizes, topology, and resource allocations remain undecided.

## [Original Request] Q4 Answer

```text
先b再a（因为资源限制）
```

The answer sets the execution order rather than removing the full-model goal:

1. **Stage B first:** establish matched real/fake accuracy on GPT-6.7B and the existing smaller Qwen configuration; run GPT-175B and Qwen full fake workflows as functional regressions. Complete the migration and B-stage validation before proceeding to A.
2. **Stage A afterward:** establish matched real/fake accuracy at GPT-175B and Qwen full model dimensions on feasible, matching topologies when resources permit. The original 1024/256 logical-rank layouts are not a requirement for physical allocations.

B-stage success does not establish full-model timing accuracy or complete the whole task. At Q4, the resource constraint did not specify a GPU count, GPU-hour budget, or available allocation. Q5 resolves the B-stage concurrent GPU ceiling below.

## [Original Request] Q5 Answer

```text
a
```

The answer selects the recommended eight-GPU ceiling:

- Stage B may occupy at most **eight H800 GPUs concurrently in total across this task's jobs**, including capture, reference, and other GPU work. This is not eight GPUs per job.
- Request only the GPUs a run needs; single-GPU capture and four-GPU reference runs do not require an eight-GPU allocation.
- The ceiling permits an eight-GPU Qwen configuration that combines pipeline communication, expert exchange, and expert-replica gradient synchronization. The exact acceptance matrix remains to be finalized.
- Carry this resource decision forward without asking for the same ceiling again. It does not specify a GPU-hour budget, establish currently available quota, or authorize a larger A-stage allocation.
- Implementation and submissions still follow the invoked interview's shared-understanding step. No GPU job has been submitted.

## Explicit Decisions and Current Authority

- This is a new task. Preserve the current implementation as the investigation baseline.
- Work in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade` on branch `trace-fidelity-megatron-upgrade`; commit verified steps promptly.
- Compare measured behavior, perform RCA, and fix demonstrated causes rather than assuming the instrumentation is incorrect.
- Q1 accepted: use matched real distributed training as the final actual-compute reference, with the three paired comparisons above. Treat compute and end-to-end step time as separate acceptance dimensions.
- Q2 accepted: migrate to `core_v0.20.0` at `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, validate it, and derive reusable skills from observed migration experience. Keep the target fixed during this task.
- Q3 accepted: mandatory model families are dense GPT and Qwen3 MoE. Exclude DeepSeek from this task's acceptance claims.
- Q4 accepted: complete B-stage smaller-model accuracy and full-model fake functional validation first, then A-stage full-model real/fake accuracy. Keep A in the final scope; select resources separately.
- Q5 accepted: all B-stage jobs together may use at most eight H800 GPUs concurrently; request fewer where sufficient. A-stage resources remain separate.
- Use the existing company image for applicable runs. Do not pull the old image from Docker Hub. The exact company image tag/digest remains unverified.
- During the invoked interview, investigation and documentation may proceed; implementation awaits shared understanding as required by `grilling`.
- The B-stage GPU ceiling is fixed; exact configurations, acceptance criteria, runtime prerequisites, and shared understanding remain interview decisions. No GPU job has been submitted.

## Interview Queue

Ask one decision at a time and record actual answers here. Recommendations are not approvals.

1. **Q1, accepted:** Matched real distributed training is the final actual-compute reference; use paired fake-mode runs to isolate instrumentation perturbation and report compute/step time separately.
2. **Q2, accepted:** Latest stable release `core_v0.20.0`, exact commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`, fixed for this task.
3. **Q3, accepted:** Dense GPT and Qwen3 MoE are mandatory; DeepSeek is outside this task's acceptance claims.
4. **Q4, accepted:** B first because of resource limits, then A. Smaller-model real/fake accuracy plus full-model fake functionality is the first milestone; full-model real/fake accuracy remains required afterward.
5. **Q5, accepted:** At most eight H800 GPUs concurrently across all B-stage jobs; allocate fewer where sufficient. This does not approve a larger A-stage allocation or substitute for quota inspection.
6. **Q6, pending:** Numerical acceptance targets for compute fidelity and end-to-end step time, grounded in the existing comparison tools while keeping their coverage limits explicit.
7. **Pending:** Parallel configurations, representative-rank coverage, semantic equivalence of inputs/routing/kernels/optimizer/schedules, repeatability, profiling perturbation, and overlap treatment.
8. **Pending:** Exact image/runtime prerequisites and experiment resource cost, based on the B-stage ceiling and a concrete matrix. Determine A-stage allocation separately when resources permit.
9. **Pending:** Migration compatibility and delivery boundaries, and the location/installation scope of experience-based skills.
10. **Pending:** Shared understanding and approval of the concrete execution plan.

## Completion Requirements

- Record fake trace compute totals and matched actual measurements, absolute/relative errors, causal evidence, and verification limits.
- Implement only justified improvements and verify their effect without hiding errors through arbitrary scaling or tolerance changes.
- Pin old/new source identities and environments; verify the migrated capture, communication metadata, simulator, and overlap behavior for the agreed matrix.
- Deliver the B-stage milestone before A-stage real allocations. Report B-stage full-model results as functional only; keep A-stage full-model accuracy explicitly pending until measured.
- Produce experience-based migration skills with evidence references and applicability limits.
- Deliver verified commits, test reports, and an English completion archive on the final work branch.

Numerical thresholds and the workload matrix are deliberately unresolved until the interview supplies decisions. Existing functional AE reports do not satisfy fidelity acceptance.
