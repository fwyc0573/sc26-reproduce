# Tensor-parallel CPU qualification failure RCA

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Exact-object read-only RCA; preserve original wrapper/platform FAIL and separate independent content review. |

The initiating application failure is the wrapper post-child source check, not a nonzero child exit. The child returned **0**, wrote a completed qualification report and printed `TARGET_QWEN_NATIVE_INPUTS_QUALIFIED tensor_parallel 120`. Original `worker.py:34-40` observed `source_hashes_unchanged=false`, retained `passed=false` / `execution_completed=false`, and returned **1**. Original FAIL remains unchanged. No fresh source release, content acceptance, timing acceptance or overlap readiness is asserted here.

| Exact object | Observed identity |
| --- | --- |
| RJob | exp-1207-133011-221429 / 3694cc34-3a61-434c-a2e7-ab338868b675 |
| Replica | exp-1207-133011-221429-cfcd2084 / 2c359a5a-6b99-4fb5-882f-2f362b1c8e07 |
| Node | gpu-h800-0084.host.platform.shaipower.com |
| Creator / resources | i-fengyicheng; codesign; 0 GPU / 16 CPU / 64 GB; restart0 |
| Terminal | container Error/exit1 at 07:45:08Z; replica Failed at 07:45:11Z; RJob Failed at 07:45:12Z |

## Wrapper, child and native evidence

The original plan, receipt and refresh business contain the same **1,723-pin** source map. The receipt binds the original plan SHA256 `5c4d08569b087b47ea35917d85e274d79ac5817f172715caa1f4c0f8c7d029b7`. The local qualification hashes to `6ed7d5bd9ba74dd559c3a162353d422a234cf4afdee18ea3720b6186fc84be10`, exactly the cloud/local digests recorded by the wrapper. The qualification reports passed/execution_completed=true,8 ranks,15 steps,120 ranksteps,8 initial-state rows,960 pipeline rows,120 MoE rows,107640 parallel rows and3993 reduction rows. These are producer observations; independent tensor/content acceptance belongs to Gauss.

Native evidence is the unchanged historical `target_qwen_tp_native_work_20261118r` directory. Original native business local path is `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_tp_native_work_business_20261118r.json`; its actual hash, plan expected hash and child's recorded native-business hash all equal `04ac0aeb4dbc30130a5b188320159fe2a02b5a8adcf57ea8afbc94f92f14a23c`. Wrapper entry checks the cloud business before starting the child; the child reports the same business identity. Native tensors and cloud refresh publication were not reread by this RCA. Native capture/source release was not regenerated or resealed.

The actual wrapper result schema writes cloud `refresh.json` and local `target_qwen_tensor_parallel_qualification_20261207m1qualification1_refresh_business.json`; it does not declare a `worker.json`. Local original refresh business SHA256 is `bc1b4877c39471c0cdfe493a364791c801f0aa9dd0ee49c50bf0372b8cce332b`. Raw copies preserve the actual names/schema.

At 07:58:05Z the original broad map has **1,717 matching / 6 mismatching** pins. Exact old/current hashes are in the companion RCA JSON and `/data/ycfeng/tmp/phase-m-qwen-qualification-20261207/tp-rca/local-source-audit.json`:

| Changed file under tests/integration/megatron_fidelity | Current filesystem mtime UTC |
| --- | --- |
| prepare_target_dense_timing.py | 2026-12-07T06:57:11.869982+00:00 |
| submit_target_native_timing.py | 2026-12-07T06:59:53.290147+00:00 |
| submit_target_overlap_operands.py | 2026-12-07T06:45:47.545803+00:00 |
| target_dense_residuals.py | 2026-12-07T07:03:20.286316+00:00 |
| target_timing_admission.py | 2026-12-07T07:04:56.490382+00:00 |
| target_timing_resource_approvals.py | 2026-12-07T07:14:36.894687+00:00 |

All **10 repository modules on the inspected non-overlap qualifier path** match their original plan pins; outer writer pins match4/4, nested replay report pins match2/2, and target Megatron plan pins match1652/1652. The retained pre-fix reference at06:45:47Z matches15/15 (including both plans); excluding the expert plan leaves14 TP-related entries, which are not14 executed modules. `qwen_parallel_replay.py` is hashed into the nested report but not imported by this qualifier and is absent from the original broad map; its nested hash matches the retained reference. No original broad-map coverage is claimed for this file.

Static call-path inspection separates the six broad-map drifts from child execution: Qwen imports Dense identity functions, not Dense main/preparation; non-overlap disables bucket-layout paths; submission/admission/residual/budget modules are not reached. The wrapper itself still requires the entire original map and correctly preserves its failure. This is a source/reference check, not a new runtime import trace. The wrapper saved only aggregate failure; the six per-file mismatches are a current reconstruction. Their mtimes precede exit but do not prove exact per-file contents at exit or uninterrupted immutability.

## Terminal timeline and platform coverage

All times below are December7,2026; HKT=UTC+8.

| UTC | HKT | Observation |
| --- | --- | --- |
| 07:45:02.926982 | 15:45:02.926982 | Exact replica stdout: TARGET_QWEN_NATIVE_INPUTS_QUALIFIED tensor_parallel 120 |
| 07:45:08.909525 | 15:45:08.909525 | Original wrapper records child0/sourceFalse/passedFalse and finishes |
| 07:45:08.946557 | 15:45:08.946557 | Exact replica stdout: ExitCode=1; container finish second07:45:08Z |
| 07:45:12 | 15:45:12 | RJob Failed/RJobFailed, Tasks with failed status: [default] |
| 07:45:14.169 | 15:45:14.169 | Original launcher logs Job Stop after terminal failure/wait exception |

Original launcher stdout records CPU_TERMINAL Failed/source_hashes_unchanged=false followed by `RuntimeError: Waited job [...] ended with status: failed`; its later Job Stop is cleanup, not the initiating application failure. `Some critical tasks failed.` and stopTimestamp at07:45:12Z are subsequent platform cleanup. Manual-stop actor, initiating reason and request time are **UNKNOWN**. Creator is not substituted for stop actor. Session56149 was not polled, stopped or relaunched.

The one collector execution verified exact personal creator/owner UIDs. Its07:44–07:47Z incident window returned **298 rows / limit3000 / has_more=false**, all bound to the requested replica/node. Historical RJob events are two startup/image-pull rows; replica historical events contain one image-pull row. Live Events are empty; existing DeepScan count0. Both audit requests failed once with30-second ReadTimeout. No query was retried.

| Query | Result |
| --- | --- |
| rjob-historical-events | PASS: 2 |
| replica-historical-events | PASS: 1 |
| rjob-live-events | PASS: 0 |
| replica-live-events | PASS: 0 |
| incident-logs | PASS: 298 incident rows |
| rjob-audit | FAIL: 30 s ReadTimeout; no retry |
| replica-audit | FAIL: 30 s ReadTimeout; no retry |
| existing-deepscan | PASS: 0 |

Collector exit1 denotes6/8 query coverage, not a child failure. No positive OOM, preemption or eviction record was returned. Empty/failed sources do not exclude unreturned events; direct child0/wrapper sourceFalse/exit1 establishes the application cause. No new DeepScan, native Pod/node log query, wider incident, cloud operation, submission, stop or relaunch was performed.

## Commands, artifacts and actionable disposition

Read `/data/ycfeng/codex-home/skills/stepmind-gpu-worker/SKILL.md`, its `references/failure-rca.md`, and runbook `/data/ycfeng/stepfun-env-handbook/stepmind-python-rjob.md`. Initialized personal environment with `set +x; source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh` before creating the Python client. Collector interpreter is Python3.10.6/BrainPP2.8.6; child reports Python3.12.13/Torch2.11.0+cu130,16 threads,chunk_elements1048576. Third-party runtime binaries were not rehashed. Exact collector command, executed once:

```bash
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -u -B /data/ycfeng/codex-home/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1207-133011-221429 --replica exp-1207-133011-221429-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-12-07T07:44:00Z --end 2026-12-07T07:47:00Z --timeout 30 --output /data/ycfeng/tmp/phase-m-qwen-qualification-20261207/tp-rca/collector
```

Local evidence checks used `python3 -B -`/path-scoped SHA256 over the original1723 map, four writer pins, two nested pins and retained closure reference; no workload was rerun. Raw captures and local audits: `/data/ycfeng/tmp/phase-m-qwen-qualification-20261207/tp-rca`. Compact exact-object JSON: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_tensor_parallel_qualification_20261207m1qualification1_rca.json`. Original artifact hashes are preserved in that JSON; original plan/receipt/business/qualification and production files were not edited.

Lead can assess independently audited content through the already accepted unchanged execution-closure route. This RCA establishes the exit cause only. The original broad-map release remains failed; receipt `freeze_released=true` means terminal lifecycle release, not successful qualification/source release. Preserve original FAIL and combine with Gauss's separate disposition before any content consumption. Do not reseal old pins or launch a retry merely to erase this verdict. New Dense job exp-1207-155550-430928 was not inspected or acted on.

Read-only check-progress self-check: this user-assigned RCA advances Ticket09's input-evidence blocker; exact-object collection, cause separation and delivery are complete. No retry/tooling/implementation expansion was needed; progress/checkpoint/tickets remain Lead-owned. No unfinished process was started by this RCA; collector tool session18750 ended naturally with exit1 after recording both query errors. Original launcher session56149 was left untouched. No commit or push.
