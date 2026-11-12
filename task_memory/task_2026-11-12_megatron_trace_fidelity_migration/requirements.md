# Megatron Trace Fidelity and Version Migration

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded the original request, worktree instruction, and unresolved interview decisions. |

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

## Explicit Decisions and Current Authority

- This is a new task. Preserve the current implementation as the investigation baseline.
- Work in `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade` on branch `trace-fidelity-megatron-upgrade`; commit verified steps promptly.
- Compare measured behavior, perform RCA, and fix demonstrated causes rather than assuming the instrumentation is incorrect.
- Migrate to the latest Megatron version after the target definition is resolved, validate it, and derive reusable skills from observed migration experience.
- Use the existing company image for applicable runs. Do not pull the old image from Docker Hub. The exact company image tag/digest remains unverified.
- During the invoked interview, investigation and documentation may proceed; implementation awaits shared understanding as required by `grilling`.
- GPU configuration and resource scope remain interview decisions. No GPU job has been submitted.

## Interview Queue

Ask one decision at a time and record actual answers here. Recommendations are not approvals.

1. **Q1, pending:** What constitutes the actual compute-time reference? Proposed: matched real distributed training is the final reference, with paired fake-mode runs to isolate instrumentation perturbation. Report compute and end-to-end step time separately.
2. **Pending:** Exact migration target: latest stable release versus a pinned current `main` commit; handling of upstream movement during the task.
3. **Pending:** Required model families and parallel configurations, representative-rank coverage, and semantic equivalence requirements for inputs, routing, kernels, optimizer, and schedules.
4. **Pending:** Accuracy criteria, repeatability, profiling overhead limits, and the treatment of overlap slowdown in diagnosis and acceptance.
5. **Pending:** GPU experiment resources and exact image/runtime prerequisites, based on a concrete matrix and cost estimate.
6. **Pending:** Migration compatibility and delivery boundaries, and the location/installation scope of experience-based skills.
7. **Pending:** Shared understanding and approval of the concrete execution plan.

## Completion Requirements

- Record fake trace compute totals and matched actual measurements, absolute/relative errors, causal evidence, and verification limits.
- Implement only justified improvements and verify their effect without hiding errors through arbitrary scaling or tolerance changes.
- Pin old/new source identities and environments; verify the migrated capture, communication metadata, simulator, and overlap behavior for the agreed matrix.
- Produce experience-based migration skills with evidence references and applicability limits.
- Deliver verified commits, test reports, and an English completion archive on the final work branch.

Numerical thresholds and the workload matrix are deliberately unresolved until the interview supplies decisions. Existing functional AE reports do not satisfy fidelity acceptance.
