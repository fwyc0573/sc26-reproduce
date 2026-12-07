# Ticket10 Dense overlap native residual candidate validation

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Closed the read-only exception review: offending row/phase fields were not retained; source proves the all-phase guard exceeds relevant CMD scope. No retry or candidate edit. |
| 2026-12-07 | Tested semantic selector uniqueness on an actual retained native step; stopped without a candidate because existing JSON selectors cannot enforce the required ownership and same-stage rank rejection. |
| 2026-12-07 | Read-only follow-up: one frozen explain_native invocation resolved the retained actual step, but still accepted a same-stage wrong rank; checked ordered-pattern applicability against all 120 retained measured-step summaries. |
| 2026-12-07 | Created a separate 15-line coordinate-guard source candidate; real projection and 11 negative controls pass, but the single bounded full-row SSH attempt stops on phase-coordinate mismatch before any full-row qualification. |

**The original JSON-only attempt STOPPED at the user's explicit semantic-ownership condition. No candidate policy JSON was created; accepted_policy=false. The later source-only scratch guard attempt and its full-row failure are recorded below.** Scope was dense_overlap native only, existing explain_case/explain_fake schema, original native pins and historical diagnostic evidence. No production/registry/fake-policy changes or platform submission. The completed preparation/provenance report remains `test_report_2026-12-07_ticket10_residual_preparation.md`, section10.

The existing120-measured-step summary proves2,100 residuals (780kernel+1,320memcpy), exact per-step16/19counts and consistent NVTX sequence. It does not alone prove each identical scalar's semantic owner. Existing JSON selectors inspect activity, NVTX names and only `before_forward/before_optimizer/after_optimizer/step`; they do not inspect scalar ordinal, adjacent command identities or the claimed source line. With separate rerun/samples_seen groups, both pre-optimizer constructors match both groups, as do both reads. After-optimizer update/norm constructors and observer/update/norm reads have the same ambiguity. `len(candidates) != 1` deliberately leaves them unexplained. `NATIVE_SOURCES` identifies source locations; its separate ordered `explain_native` algorithm is not a JSON selector and was not substituted for this case.

| Pinned source statements inspected | Corresponding observed category / limit |
| --- | --- |
| schedules.py:2357;2397,2444 | Scalar zeros initialization and four token additions |
| training.py:3601,3603 | Last-stage vstack/sum/div reporting |
| rerun_state_machine.py:268,270; training.py:3287,3294 | Before-optimizer constructors/reads; identical selectors cannot distinguish the two owners |
| core020_capture.py:596–607, especially600; common_utils.py:379,381,385,402,404 | After-optimizer scalar operations; exact source statements exist, but JSON matching cannot assign each row uniquely |
| training.py:3470,3486–3488,3498,3531–3537 | Source execution order places rerun/sample-count before optimizer and update/stat reductions after it; JSON schema has no per-source sequence selector |

## Actual CPU validation

Only the exact rep0/rank0/ordinal5 row was streamed from `repetition0_nvtx.unknown_activities.jsonl` under the existing personal cloud output. All16original residuals and actual forward/optimizer compute phase boundaries were retained. The projection omits owned compute rows (`activities=[]`) because this test checks residual classification only; no compute-duration qualification is claimed. Python3.12.13, CUDA_VISIBLE_DEVICES empty, frozen analyzer source snapshot, no GPU/client initialization. Full120-step scanning was not repeated after this stopping condition.

| Check using unchanged explain_case/explain_fake | Actual result |
| --- | --- |
| Separate semantic groups, required unique assignment | qualified=false;16residuals,11unexplained scalar memcpys;5kernel rows assigned |
| Diagnostic control merging scalar sources into four families | qualified=true on this one step; NOT published as a candidate because individual source ownership is lost |
| Corrupt a required NVTX scope on that actual step | Rejected, qualified=false |
| Remove one actual residual row | Rejected, qualified=false |
| Pass rank2 for actual rank0 step | Rejected by stage-dependent expected counts |
| Pass rank1 for actual rank0 step | **Not rejected**, qualified=true; existing matcher does not bind rank argument to label and ranks0/1 share counts |
| Replace a merged scalar group's source text with an unproven source | **Not rejected**, qualified=true; source text is required but not semantically checked |

Thus no120/120 candidate-qualified result or complete negative-control PASS is claimed. Collapsing semantic owners just to obtain that result would violate the requested stopping condition. Resolving this would require an independently reviewed matcher capability/identity decision beyond this policy-only scope; no workaround or extension was implemented.

Exact validation command (already run; the script deliberately refuses to overwrite its two existing result files):

```bash
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/analysis_source/tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/check_native_candidate_schema_20261207formal5.py
```

## Exact evidence and source identity

- Actual cloud root: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/ticket10_residual_formal5_native_20261207cpu1`; SSH mapping `/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/ticket10_residual_formal5_native_20261207cpu1`. This check reads only `repetition0_nvtx.unknown_activities.jsonl` through the exact selected row, with identity guard,60sremote timeout and2GiBaddress-space limit.
- Original180-step/120-measured evidence: `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/native_unknown_stream_summary_20261207cpu1.json`, SHA256 `16b6f14ea4f4950592b774f69e86ce96b41aa37fff64e365ec443fdea67af9de`.
- Actual residual-step projection: `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/native_candidate_step_20261207formal5.json`, SHA256 `345f0094cce2ae4b63d5fd74d6a3b9d32b3290618a2d1250df6b4e8c2dbd3e6c`.
- Validation script: `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/check_native_candidate_schema_20261207formal5.py`; result `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/native_candidate_schema_check_20261207formal5.json`, SHA256 `0e8acb75512ceff1cfe341f902a28e3f1ebb3e27b45b535ffca72809dc035ea4`. Policies existed only in memory as positive/negative diagnostic controls.
- Frozen analyzer: `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/analysis_source/tests/integration/megatron_fidelity/target_dense_residuals.py`, SHA256 `cbd17e53561ab57894d61bec7e1263827f0f2807054e367b12b48e718b9a7e71`; its source map is `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cpu_plan.json`.
- Original capture source-map snapshot: `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/historical_identity/target_dense_overlap_native_timing_submission_20261121b3formal5.json`, SHA256 `72d30db5ff609f76ba1826f07b0856410df173a7c84f09c62d83587c46004810`. Original producer exp-1125-172619-975101; target commit685fb8bd970185e9ac3283fe32a5d6667bf4b268. Full original manifest is retained without rebinding.

The following six inspected source pins were copied exactly from that original capture receipt and all six bytes matched; these are relevant-source checks, not a claim that the entire historical manifest matches current source:

| Exact original path | Original SHA256 |
| --- | --- |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/pipeline_parallel/schedules.py` | `4d1c5904df165b8917029602466ebb0f5409db591b912e6969f4561ecc385171` |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/training.py` | `8b00df47652bb8989b8f176d71c4c51fb63773f788f216c9d1c7a17fc6744de9` |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/rerun_state_machine.py` | `628f9550686505275eddfda7f444ebee51c573f0790d6927027444660f51a5ea` |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/training/utils/common_utils.py` | `ed07b9be226fa24021cc6f342bd17b72796ffe9d5a9638ec2d01900d9b4f4505` |
| `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py` | `42057bb1cdbb2e8d710608a6d35ce5e4b90b95a2b6d260302cde9161c70d042d` |
| `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/cmd.py` | `24724f6b4930acc3582eb1706377035d33ebdb63b74cefc7bb79ecd0f275e2ba` |

Previously recorded historical manifest drift in audit_old_dense_work.py,target_dense_fake_work.py,target_timing_cases.py,target_work_audit.py remains open and unchanged. No old source/policy hashes were refreshed. Current formal-source acceptance remains outside this historical result. No simulation comparison was performed; predicted/actual absolute or relative errors are not applicable.

Scope self-check: source/selector feasibility and exact actual-step refusal verified; no broader probes, source fixes or candidate acceptance. This policy-only attempt stops here for Lead review.


## Read-only follow-up: reuse the existing ordered native matcher

**The existing ordered algorithm is reusable for historical dense_overlap diagnosis; no native count parameterization is indicated. It does not fix same-stage identity by itself.** This follow-up does not reverse the JSON-only STOPPED result above or create a candidate. Current and frozen `target_dense_residuals.py` are byte-identical at SHA256 `cbd17e53561ab57894d61bec7e1263827f0f2807054e367b12b48e718b9a7e71`.

One local CPU invocation imported only that frozen analyzer and called `explain_native` on the retained actual rep0/rank0/ordinal5 projection, then on the same projection with rank1 as the negative control. Environment: Python3.12.13, CUDA_VISIBLE_DEVICES empty, PYTHONDONTWRITEBYTECODE=1, OMP/MKL/OPENBLAS_NUM_THREADS=1, SIMULATOR_HARDWARE_TYPE=H800_SXM, and the frozen fidelity directory as PYTHONPATH. No SSH read, export, job, snapshot edit or new result file was needed.

| Actual frozen-function check | Observed result |
| --- | --- |
| `explain_native(step, 0)` | qualified=true;16 residuals;0 unexplained;all8 semantic groups have exact counts |
| Kernel groups | initialization1;accumulation4, one in each forward gap0/1/2/3;loss reporting0 on rank0 |
| Ordered scalar ownership | rerun_decision2;samples_seen2;observer_norm1;update_success2;norm_statistic4;total11 |
| `explain_native(step, 1)` on the same rank0 projection | qualified=true;wrong-rank rejection FAIL |

The inspected original source order supports the existing11-row scalar specification: rerun construct/read, samples_seen construct/read, then after optimizer observer read, update construct/read, and norm read/construct/read/read. In particular, core020_capture.py:600 observes `float(norm)` but returns the original optimizer result; common_utils.py:379 then constructs from that original statistic before the two `.item()` calls at381/385. This supports reuse of the existing ordered source mapping; it does not add a CUDA caller backtrace or repair historical source drift.

**120-step applicability, using the already retained small summary:** all3x4x10 measured coordinates exist; every step has4 forward boundaries, an optimizer boundary and passing retained provenance guards. Each rank has exactly one observed sequence repeated30 times. All120 scalar sequences match the existing function's11-row construct/read pattern and before/after-optimizer placement. Native expected counts and observed counts have **zero difference**: ranks0/1 each16=5kernel+11memcpy; ranks2/3 each19=8kernel+11memcpy, with the extra3loss-reporting kernels. No count allowance should be raised. These are summary checks, **not120/120 explain_native qualification**: the summary does not retain each add's exact gap relative to every forward end, so that branch cannot be rerun for all120 from these summaries. Only the retained real rank0 projection demonstrated gap0/1/2/3 directly. Owned compute rows remain omitted, so no compute duration is qualified.

**Single recommendation, for independent review after the source freeze:** reuse `explain_native` unchanged in its group definitions, ordered scalar specification and counts; add fail-closed coordinate binding before assignment: the supplied rank must agree with the exact rank in the step label and any explicit `step.rank`; the label sample must agree with any explicit ordinal. Relevant CMD phase `rank`/`iter` fields must agree with that coordinate, and `stage` must agree with the existing case geometry at the case-aware entry. This needs an identity guard, not different counts or duplicated scalar groups. The current dispatcher already permits an explicit `policy="dense"` override for a dense-family native case, including dense_overlap; this is enough for a task-local diagnostic and needs no registry change. Preserve the original receipt/source-map checks before that call and identify the result as historical. The string override itself does not validate source hashes and returns the old non-overlap NATIVE_EVIDENCE reference, so it must not be presented as a source-bound file policy or current formal acceptance. Default dense_overlap policy remains None/refused. No shared-code change or alternate policy mechanism was implemented here.

**Cannot infer:** full120-step ordered-kernel qualification or all phase-field identity checks from the coarse retained summaries; rejection of same-stage wrong rank from the unchanged function; current formal-source compatibility from these historical traces. Resolving the first requires streaming the same120 exact measured JSONL rows through the reviewed entry checks and existing matcher, without recapture. Historical manifest drift remains a separate preserved acceptance boundary. No candidate JSON, accepted marker or fake policy exists.

Minimal reproduction of the two frozen calls from this follow-up (the single executed inline invocation additionally asserted the120-coordinate/sequence summary checks):

```bash
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/analysis_source/tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python -B - <<'PY_REPRO'
import json
from pathlib import Path
from target_dense_residuals import explain_native
step = json.loads(Path('/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/native_candidate_step_20261207formal5.json').read_text())
for supplied_rank in (0, 1):
    result = explain_native(step, supplied_rank)
    print(supplied_rank, result['qualified'], result['unexplained_activity_count'])
PY_REPRO
```

Expected and observed call outputs: `0 True 0` and `1 True 0`; the second is the explicitly retained negative-control failure. Source and projection identities remain those recorded above. Scope self-check against requirements/plan/Ticket10: the requested feasibility question and one real-projection experiment are complete; broader qualification, code repair, formal acceptance and platform work remain outside this read-only follow-up. No additional probes are required for this answer.


## Scratch coordinate-guard candidate: projection PASS; full-row validation FAIL

The user authorized a separate source-only candidate after the read-only follow-up. Only the independent `coordinate_guard_candidate/target_dense_residuals.py` was edited. Its15added lines bind the supplied rank to the exact native label and explicit rank/ordinal when present, and check phase rank/iter/stage using the frozen Dense registry geometry. Group definitions, ordered ownership, expected counts, NATIVE_SOURCES and NATIVE_EVIDENCE are unchanged. No JSON schema or registry change was made.

| Actual CPU check | Result |
| --- | --- |
| Original function on actual rank0/sample5 projection, supplied ranks0 and1 | Both qualified=true; same-stage bug reproduced before creating the changed copy |
| Scratch function on the same actual rank0 projection | qualified=true;16residuals;0unexplained |
| Scratch negative controls | **11/11 rejected**: supplied wrong rank, explicit wrong rank, explicit wrong ordinal, wrong label rank, wrong label sample, malformed label, wrong phase rank, wrong phase iter, wrong phase stage, wrong residual scope, missing activity |
| One bounded SSH stream over the exact known JSONL paths | **FAIL**, `ValueError: Native Dense residual phase coordinate mismatch` on the first full measured row before any full-row qualification was recorded |
| Full120actual measured-row qualification | **NOT COMPLETE:0/120 completed**, not a candidate PASS |

The full-row failure is distinct from the filtered projection test. The retained projection has only7forward/optimizer compute phase ranges; the previously retained rep0/rank0/sample5 boundary record has6,608phase ranges. The scratch guard checks every full phase range. The stream stopped before recording the mismatching scope/field or a profile trailer, so its exact offending field/value and the full JSONL digest were **not newly verified in this attempt**. No particular scope may be ignored or treated as valid on this evidence. Do not weaken the guard, adjust counts or infer120-step success from the projection. The original retained JSONL identities and historical counts remain prior evidence, not a successful result of this failed validation.

The single SSH attempt used personal identity `i-fengyicheng`, remote `timeout60s`, local stream deadline70s and2GiBaddress-space limits, with no whole-file load. It selected measured original rows without changing any residual or phase fields; only the absent owned-compute list would be supplied locally as `activities=[]`. The failure occurred after1.433216seconds. The local SSH child was closed; no retry, second cloud read, new capture, platform operation or expansion of the scan was performed. Because the attempt stopped early, later repetitions were not scanned. accepted_policy=false and formal_timing_fidelity=false remain explicit.

Exact independent artifacts (all beneath `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/coordinate_guard_candidate/`):

| Artifact basename | SHA256 |
| --- | --- |
| `target_dense_residuals.py` | `76ef91065257d85b3e8fd5516b65642482c96bf2e18664cfc535fcfd82616db3` |
| `coordinate_guard.diff` | `acf03b17473c373760415d722c936a000c345a14b2d0fd607e962cb3c8b9ed64` |
| `before.json` | `ad363c19c2cf5ac1540bdbe83201817d6973f34c28810352059cf577676304ea` |
| `validate_coordinate_guard.py` | `0175cf05c07f578f85ff7fa5da2758f583acae52da91d13bd4bc35e73c533a0d` |
| `result.json` | `ef536f8409393949f8054364000ca062326f1015ab3acd7d6b0e1830b4b7ec7b` |

`coordinate_guard.diff` is a small unified diff against the unchanged frozen source. `before.json` preserves the real reproduction; `result.json` preserves the failed validation and all11negative-control outcomes; `ssh_stderr.log` is empty. Existing result files are deliberately not overwritten by the validator.

Exact validation command, already executed once (do not rerun against the existing result path):

```bash
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/analysis_source/tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/coordinate_guard_candidate/validate_coordinate_guard.py
```

Closure checks: candidate/validator/embedded remote syntax PASS; frozen execution pins21/21MATCH before and after; relevant original native source pins6/6MATCH before and after; active worktree residual source remains SHA256 `cbd17e53561ab57894d61bec7e1263827f0f2807054e367b12b48e718b9a7e71`; cpu_plan SHA256 remains `1b1d80e020fb8e55427a20039cab4b3f3cd04e3486c7e6bbbc8358279742271e`. No existing analysis_source, worker, launcher, production, registry or active pinned source was edited; no policy JSON, accepted marker or commit was created.

Scope/check-progress closure: the scratch change is reviewable, but its full-row acceptance is FAILED and the120-step requirement is unfinished. Under the user's explicit single-bounded-read stopping condition, stop here. The concrete remaining gap is identification and review of the mismatching full phase coordinate, followed by actual full-row validation; neither is inferred from the filtered projection. Historical manifest drift remains preserved independently of this guard failure.

## Exception context review and branch closure (read-only)

**FAIL remains; accepted_policy=false; full-row qualification remains 0/120.** Only this report is updated. The candidate, diff, validator, result and frozen analyzer retain their recorded SHA256 values. No matcher rerun, cloud read, capture or platform operation was performed in this review.

**The actual failing rank/sample and phase.fields were not retained.** `coordinate_guard_candidate/result.json` has `steps=[]`, `cloud_read_attempts=1`, and only `ValueError: Native Dense residual phase coordinate mismatch`; `ssh_stderr.log` is empty. In `validate_coordinate_guard.py:231`, the matcher throws before the successful-row append at233. The saved rank0/sample5 projection and prior stream ordering are not the exception record and cannot establish its offending fields. The single missing exception-evidence item is that full row's coordinate and offending phase object; no substitute is inferred.

**The unconditional guard exceeds the requested relevant CMD phase scope.** Frozen `analysis_source/tests/integration/megatron_fidelity/analyze_nsys_launches.py:183-184,210-216` turns legacy `*_finalize_model_grads_func` ranges into synthetic compute/comm phases with only `op`, `native_call`, and `phase` fields, lacking rank/iter/stage. Line198-199 also creates replay_io phases without coordinates. Lines442-445 collect every range carrying a phase key; lines555-561 select by process/time, without restricting to parsed CMD phases. These source paths establish that not every phase_ranges entry has CMD coordinates; they do not identify which entry triggered this failure. No exclusion or relaxed guard was implemented.

**Reset and outer NVTX are distinct.** The pinned `megatron/profiler/cmd.py:235-255` builder emits all coordinate keys when it builds a label, but values may be the string `None`; ordinary outer CMD labels have no phase. `reset_current_cmd:561-567` only clears current-CMD state and emits no NVTX. Frozen `analysis_source/tests/performance/analyze_nsys_cmd_kernel_breakdown.py:95-110` requires coordinate keys for parsed CMD labels. Missing synthetic fields, CMD `None` values and reset behavior must therefore remain separate; reset is not an established cause.

**Geometry review:** the scratch `get_case("dense")` lookup adds a registry dependency to an already four-rank Dense algorithm. It does not establish dense_overlap identity and must not become a new overlap prerequisite. The copy remains unchanged for Lead review.

Scope checkpoint against requirements/plan/Ticket10 and the latest explicit stop: the requested retained-context/source audit is complete; the 120-row attempt remains unsuccessful. No additional probe or repair is needed for this report. This branch is closed; Lead owns any subsequent minimal correction and acceptance decision. Historical-source mismatch remains preserved, with no accepted policy or current formal-source qualification.



## CMD-phase-only scratch revision: actual historical 120-row PASS

**A new independent source candidate passes the historical residual checks; accepted_policy=false and formal_timing_fidelity=false remain explicit.** The previous candidate/result remain unchanged, including their FAIL and missing exception context. This revision does not reconstruct that lost context or create a policy JSON.

The pre-recorded hypothesis and falsification conditions are `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cmd_phase_guard_candidate/hypothesis.md`: synthetic ranges are not CMD labels, so only actual CMD phases require coordinates. The strict predicate uses the retained projection's `cmd_trace|` text prefix followed by the existing frozen `parse_cmd_nvtx_label`. Prefixed labels that fail parsing, omit phase, differ from stored fields, or disagree on rank/iter/stage are rejected. Missing coordinates never cause a CMD label to be skipped. Stage is `rank // 2`, restricted to this existing four-rank/two-stage Dense algorithm; no registry or geometry interface was added. The only source diff is one import adjustment and18guard lines before the original body. All ordered ownership, NATIVE_SOURCES, exact counts and downstream phase handling are unchanged; non-CMD scopes remain in the input.

| Executed CPU check | Observed result |
| --- | --- |
| Original matcher on actual rank0/sample5 projection with supplied ranks0/1 | Both qualified; original same-stage defect reproduced |
| New matcher on that unchanged real projection | Qualified;16residuals;0unexplained |
| Local rank/label/CMD-field/scope/count negative controls | 29/29 rejected, including CMD coordinates missing from both label and fields |
| Frozen analyzer on in-memory SQLite with legacy finalize/collective/replay_io NVTX | Actually generated3synthetic phases without coordinates; real projection plus these phases qualified; malformed actual CMD still rejected |
| One bounded SSH stream, original measured rows | **120/120 qualified**, exact3repetitions x4ranks x10samples5-14 |
| All actual CMD phases | 394,140 parsed/text/stored-coordinate checks passed;394,800non-CMD phases excluded only from coordinate checks |
| Original ordered residual accounting | 2,100explained;0unexplained;all8groups exact:780kernel+1,320memcpy |
| Per-step counts, across30steps per rank | ranks0/1 always16; ranks2/3 always19; no count relaxation |
| Actual-row negative controls | Wrong same-stage rank120/120 rejected; missing/wrong rank/iter/stage on each row's first actual CMD720/720 rejected |
| Input/source integrity | All3original JSONL hashes and all180remote coordinates verified;120measured rows transmitted;21/21execution pins,6/6relevant original source pins and29/29preserved artifact pins match; active source unchanged |

The only SSH read took9.901014s, with60sremote/70slocal deadlines,2GiBlimits and retained max-line bounds. All original raw row hashes and per-profile full/measured hashes are recorded. No native profile download, export, new capture or platform operation occurred. The validator establishes row context before each matcher call; any phase-guard exception carries its index, full scope/fields, parsed fields and expected coordinate into `failure_context.json`. No matcher failure occurred in this revision.

Exact scratch root: `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cmd_phase_guard_candidate`. Small review summary: `summary.json` (60,646bytes); detailed `result.json` is retained unchanged (36,665,645bytes), including per-row non-CMD text signatures. Large original profile/SQLite/launch artifacts remain at the previously recorded personal-cloud paths. The exact3JSONL paths and original hashes are in both results' `profiles` entries; no additional paths were searched.

| Scratch artifact | SHA256 |
| --- | --- |
| `hypothesis.md` | `45a35895f372cd0ea5408b2dcd6527168f4ac59f62731cae28f70988f472ae49` |
| `target_dense_residuals.py` | `7693c759ebdc82f53615d65e6c3f86adef24f312041f7470e63941a899a08b87` |
| `coordinate_guard.diff` | `dfa35274c658027c043ab4cfd73634c21524735e76dbd3a685559e41f1ad7b82` |
| `validate_cmd_phase_guard.py` | `78d7d98cd306b1d22211a90b7bc3caff3aaf3e2988217830e2bc8567e0371146` |
| `local_result.json` | `1ef6767b4d56d485a2606cc8ac076904a1703b53a34016c1cc83035f67ee426d` |
| `result.json` | `a62730ac5735a2609a6c95af66818f6386b0d73fda22c8022e5b2cf1c240f50d` |
| `summary.json` | `c8aac6629d4fbd87eb59ff5c1005cfd2124a9bf5943a4e2fe474897b773f3358` |
| `preserved_artifacts.json` | `7c2bee9202d5b3d75976d9b26b4c9d2b9c78032aec13ba8657049af5a43baab6` |

Exact executed commands (Python3.12.13; first command made zero cloud reads; existing result paths must not be reused):

```bash
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/analysis_source/tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cmd_phase_guard_candidate/validate_cmd_phase_guard.py --local-only
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SIMULATOR_HARDWARE_TYPE=H800_SXM PYTHONPATH=/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/analysis_source/tests/integration/megatron_fidelity /data/ycfeng/envs/megatron-core020-cu130/bin/python -B /data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/cmd_phase_guard_candidate/validate_cmd_phase_guard.py
```

Scope checkpoint: the explicitly authorized scratch revision, local falsification controls and single bounded actual-row validation are complete. No retry, policy-schema expansion or production/registry/job edit was needed. Original historical manifest drift in audit_old_dense_work.py, target_dense_fake_work.py, target_timing_cases.py and target_work_audit.py remains preserved. This is ordered historical residual attribution, not current formal-source acceptance; owned compute rows remain absent, so no compute-duration or numerical-fidelity result is qualified. Ticket10 as a whole remains open; Lead owns independent review and any subsequent use. This bounded branch stops after delivery.


## Production adoption and focused regression closure (2026-12-07)

**PASS for the authorized guard/test implementation slice; frozen for Lead integration.** The independent `review_2026-12-07_dense_flags_and_residual_candidate.md` accepted minimal adoption with no P1. Its residual P2 is resolved by replacing the incomplete fixture with parser-producible CMD text carrying actual rank/stage/iter, operation, state, batch and UID. No missing-text bypass was added. The separate Dense preparation finding remains Lead-owned.

Only `tests/integration/megatron_fidelity/target_dense_residuals.py`, `tests/unit_tests/profiler/test_target_dense_residuals.py` and this report belong to this implementation slice. Production source is byte-identical to the already validated CMD-only scratch. The change is one import adjustment and18guard lines; the original ordered body, counts, NATIVE_SOURCES and NATIVE_EVIDENCE are unchanged. The guard rejects same-stage rank substitution, step-label/explicit-coordinate disagreement, malformed actual CMD labels, missing/wrong rank/iter/stage and parsed/stored-field disagreement. Non-CMD synthetic phases remain available to original matching. `ValueError.phase_context` retains the offending phase and parsed/expected fields. Stage remains the existing four-rank Dense constraint `rank // 2`, with no registry dependency.

| Frozen implementation file | SHA256 |
| --- | --- |
| `tests/integration/megatron_fidelity/target_dense_residuals.py` | `7693c759ebdc82f53615d65e6c3f86adef24f312041f7470e63941a899a08b87` |
| `tests/unit_tests/profiler/test_target_dense_residuals.py` | `b3d47d0056fa1628d7f836923855c83200361ff8389625b2dbd3537444462801` |

**Actual CPU qualifier closure gate:** before the production edit, inspected the actual non-overlap `expert_replicas` and `tensor_parallel` qualifier call paths, including deferred imports. A local reject-import probe followed the real qualifier's target-source insertion order and exercised its CPU identity function without importing `target_dense_residuals`. The ten local qualifier modules, wrapper/launcher/plans and nested hash-only dependency in `/data/ycfeng/tmp/phase-m-qualifier-closure-before-fixes-20261207.json` were15/15unchanged before and after this slice; the final read-only digest check also matches15/15. An initial probe used the wrong sys.path order and hit an unrelated current-Megatron circular import; correcting the probe to the actual main order passed without any source repair.

The two original `target_qwen_{expert_replicas,tensor_parallel}_qualification_20261207m1qualification1_refresh_plan.json` source maps nevertheless broad-pin the residual file. Both now contain this additional exact drift, outside their inspected actual non-overlap call paths:

```text
path: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/tests/integration/megatron_fidelity/target_dense_residuals.py
original: cbd17e53561ab57894d61bec7e1263827f0f2807054e367b12b48e718b9a7e71
current:  7693c759ebdc82f53615d65e6c3f86adef24f312041f7470e63941a899a08b87
```

This drift was recorded during production adoption at approximately15:04HKT. Original maps, pre-existing drift and wrapper FAIL remain unchanged. Unreachable-code evidence does not turn these jobs into a fresh qualification release; `fresh_qualification_release_asserted=false` remains required.

| Executed local CPU check | Actual result |
| --- | --- |
| Entire residual test file, before adoption | 23passed /20failed,0.54s |
| Entire residual test file, after adoption | 46passed /20failed,0.63s |
| Four new regression families separately | 23/23passed,0.10s |
| Before/after failed node IDs | Same20nodes:4Dense fake-policy cases and16Qwen fake-policy cases; no added failing node |
| Production versus validated scratch; original ordered body/source constants | Byte equality PASS; original body and both native constants unchanged |
| Scoped `git diff --check` | PASS |

The20existing failures all stop at the historical fake-policy source gate: `Fake residual policy source changed: /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py`. Their original hashes were not refreshed. The entire file is therefore **not all green**. Added persistent coverage includes four-rank same-stage substitutions,12CMD-field mutations, five step-coordinate conflicts and two actual-analyzer synthetic-phase cases. Each synthetic case uses in-memory SQLite to generate all three reachable legacy finalize/collective/replay_io phases; original group counts remain exact.

Executed test environment: Python3.12.13, no visible CUDA devices, one OMP/MKL/OpenBLAS thread, H800_SXM simulator configuration,60s timeout and30GiB memory scope. Working directory is `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`.

```bash
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SIMULATOR_HARDWARE_TYPE=H800_SXM timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_target_dense_residuals.py
env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SIMULATOR_HARDWARE_TYPE=H800_SXM timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q -p no:cacheprovider tests/unit_tests/profiler/test_target_dense_residuals.py::test_native_step_rejects_same_stage_rank_substitution tests/unit_tests/profiler/test_target_dense_residuals.py::test_native_cmd_phase_requires_parsed_coordinates tests/unit_tests/profiler/test_target_dense_residuals.py::test_native_step_coordinate_fields_must_agree tests/unit_tests/profiler/test_target_dense_residuals.py::test_native_synthetic_phases_do_not_require_cmd_coordinates
git diff --check -- tests/integration/megatron_fidelity/target_dense_residuals.py tests/unit_tests/profiler/test_target_dense_residuals.py task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_ticket10_native_residual_candidate.md
```

Retained logs are `/data/ycfeng/tmp/ticket10-residual-formal5-native-20261207/production_adoption/{baseline,after,regressions}.log`. No test rerun was needed during final report closure. The prior CMD-only scratch result remains120/120historical measured rows qualified,2,100explained/0unexplained and840/840actual-row negative controls rejected; this adoption reused the exact tested source without another cloud read. The original all-phase FAIL remains0/120with its missing exception context and unchanged artifacts.

Check-progress self-check against requirements/plan/Ticket10: actual qualifier isolation, reviewed guard/fixture adoption and focused regression verification are PASS; this report completes the bounded implementation handoff. D1-D7 are CLEAR within this slice; S1-S6 reveal no new defect in its scope, edges or acceptance criteria. Stop after this freeze; Lead owns integration and any fresh source-bound evidence. Ticket10 formal validation remains unfinished. Historical manifest drift, absent owned-compute rows, `accepted_policy=false` and `formal_timing_fidelity=false` remain explicit; no compute-duration/5%/10% result or current formal policy acceptance follows. No registry, qualifier closure, timing file, progress record, frozen analysis_source, prior candidate/result, job or platform state was changed by this slice. No cloud read, commit or push was performed during production adoption.
