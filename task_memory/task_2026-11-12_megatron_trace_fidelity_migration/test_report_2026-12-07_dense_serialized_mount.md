# Dense serialized cloud mount: scratch fix candidate

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Applied the independently reviewed SDK fix, verified actual CLI branches, preserved qualifier closure, and resealed four unexecuted plans. |
| 2026-12-07 | Reproduced Ticket09's real admission blocker with the approved rank0 plan and current SDK; verified a minimal isolated fix and preserved active pinned sources. |

The candidate fixes the mount admission mismatch in scratch only. The approved cloud mount passes real SDK serialization; missing, wrong-source, wrong-destination and extra mounts refuse. Repository code, budgets, registry, tickets and progress remain unchanged. This is controller verification, not Ticket09 numerical closure or an MG/fidelity PASS.

Scope follows requirements.md's top accepted Phase M consensus and tickets/09-legacy-non-overlap-simulation.md. The lead retains B4 actual results and remote publication. No commit, push, platform client call, authentication, submission, GPU allocation, reservation or final plan publication was performed by this verification.

## Cause and smallest change

The supplied evidence is `/data/ycfeng/tmp/dense-preparation-live-20261207/serialized_mount_mismatch.json`. Current BrainPP `struct.py:865–902` writes `mount_config` into Pod annotations, with `juicefs+` removed. The actual `ResourceConfig -> RJob -> submit_target_dense_timing_matrix.serialize_job` output therefore contains:

```text
payload["template"]["metadata"]["annotations"]["mount.brainpp.cn/juicefs"]
= s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp
```

The container has no `mounts` field. The current admission incorrectly compares that absent field with the approved `juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp` list.

The production diff replaces two lines with seven: require exactly one approved JuiceFS S3 mount; remove exactly `juicefs+`; compare the entire `mount.brainpp.cn/` annotation mapping with that single expected entry. Source and destination remain byte-exact. Missing annotations and any additional JuiceFS/GPFS/token/workspace/config entry refuse. There is no optional mount skip, container-field fallback, new registry or schema. Other resource checks are unchanged. Existing unrelated SDK annotations remain accepted.

The actual existing unit test is `tests/unit_tests/profiler/test_target_timing_budget.py`, not the suggested integration path. Its hand-built container-mount fixture misses this SDK behavior. The separate small fixture diff switches it to the SDK annotation shape; the scratch controller regression exercises the real serializer and mutation refusals. Neither proposal has been applied to repository tests.

## Exact environment and authorization

Working directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`. Interpreter: `/data/ycfeng/tmp/stepmind-env/bin/python`, Python **3.10.6**, GCC 11.3.0; BrainPP **2.8.6**; no conda activation. CUDA is hidden. No pytest installation or new dependency is needed; the controller regression uses unittest.

The regression reads the actual task `target_dense_preparation_20261207m1denseprep_rank0_plan_prepared.json` and calls the unchanged `require_staged_budget(plan, "operand_diagnostic", "rank0", 0, TASK)`, using the existing registered budget. Candidate and original authorization results are equal. It builds the exact native executor ResourceConfig and worker command, then calls the real `serialize_job`; it does not call an executor or dry-run submission entry point. Network connections are prohibited, and guarded client/spawn/reservation functions are asserted uncalled.

- Canonical approved plan SHA-256: `9474c8d55bd67f04c162e22c516396a808e4e3fc91f166e7c90b97b93096476a`.
- Registered budget file `resource_budget_dense_preparation_20261207m1denseprep_rank0.json`, SHA-256: `077f04026378e3bda9d674d4066d4d03a328fd6ca32cefb5977d739678c1c03b`.
- Approved resources: 8 CPU, 1 GPU, 128 GB (`128000Mi` serialized), 1 replica, H800, existing digest-pinned company image; 105-minute diagnostic cap, no replacement. Serialization allocates none of these resources.

## Commands and observed results

All commands below ran from the working directory above. Variable assignments abbreviate the exact executed absolute paths; the original commands supplied these same environment values inline.

```sh
scratch=/data/ycfeng/tmp/dense-preparation-live-20261207/mount-fix-candidate
controller=/data/ycfeng/tmp/stepmind-env/bin/python
export CUDA_VISIBLE_DEVICES='' SIMULATOR_HARDWARE_TYPE=H800_SXM
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp

# Expected exit 1, with the original repository module.
env -u MOUNT_FIX_ADMISSION "$controller" -B "$scratch/test_serialized_mount.py"   SerializedMountTest.test_approved_real_sdk_serialization > "$scratch/original-final-red.log" 2>&1

# Expected exit 0, using only the independently loaded scratch admission module.
MOUNT_FIX_ADMISSION="$scratch/target_timing_admission.py"   "$controller" -B "$scratch/test_serialized_mount.py" > "$scratch/candidate-final.log" 2>&1

git apply --check "$scratch/target_timing_admission.diff" "$scratch/test_target_timing_budget.diff"
git diff --check
"$controller" -B "$scratch/verify_integrity.py" > "$scratch/integrity-final.json"
```

| Check / passing condition | Observation | Verdict |
| --- | --- | --- |
| Original must reproduce the exact blocker | Exit 1; one test errors with `ValueError: Serialized cloud mount differs from staged allocation` at original admission line388; authorization succeeds first | Expected RED reproduced |
| Candidate must accept actual approved serialized rank0 resources | Positive case passes; actual annotation equals the approved source/destination after SDK prefix removal | PASS |
| Required SDK mutations must reject | 7/7 reject: missing mount, wrong source, wrong destination, extra JuiceFS, GPFS, token and workspace mount | PASS |
| Annotation mutations must reject | 8/8 reject: missing metadata, missing annotations, missing key, empty value, retained juicefs+ prefix, duplicate mount, legacy container-only mount, extra config annotation | PASS |
| Other resource checks must remain enforced | CPU, GPU, memory, image, replicas and tags: 6/6 reject | PASS |
| Final candidate regression | 4 unittest methods, 22 scenarios (1 positive +21 refusals), 0 failures/errors; 0.095s reported test runtime | PASS |
| Both proposed patches apply and parse without changing repository files | `git apply --check`, `git diff --check`, Python3.10 AST parse of candidate/controller test, compile of proposed updated unit test | PASS |
| Existing bytes remain intact | 1765/1765 recorded file hashes unchanged, including all1752 plan source/input pins, SDK files, actual prepared plans, budget files, registry and existing unit test | PASS |
| No local reservation/final plan/business publication | rank0 final `_plan.json`, `_submission.json`, `_business.json` absent before and after; client, spawn and reservation mocks uncalled; no network access | PASS |

`original-red.log` and `candidate-green.log` retain the initial red/green loop; the `*-final` logs use the final regression proposal. Two pre-existing Paramiko TripleDES deprecation warnings appear in the SDK imports. An initial ancillary assertion requiring unchanged global HEAD failed because the lead concurrently published `a8331e4c42bbaad7f76e1774263cce3f703d25d4` over `e4ef77f5acabc7ea1811ebb4d2ea196cde68a39b`; all1765 byte comparisons passed. The final integrity check correctly treats global HEAD as informational and verifies only preserved files and unpublished destinations.

No simulated or measured GPU timings were produced, so predicted/actual values and timing errors are not applicable. The full repository pytest suite and platform admission/submission were not executed. The unit-fixture proposal is apply/syntax checked; runtime evidence comes from the actual SDK controller regression.

## SHA-256 identities

Complete original file identities are in scratch `before.json`; `after.json` and `integrity-final.json` record unchanged-byte evidence. Paths for current files are identified above; all digests below cover complete file bytes.

| Artifact | SHA-256 |
| --- | --- |
| Current repository admission | `8288ab524fef4c949e59da8991628c8937d9e2dd36d4f92a70a35723bdc5fb0e` |
| Scratch candidate admission | `e89e50ac29e44443743e466223dec9646402d5aa1dde6edaa51b1999f92e3cb4` |
| BrainPP SDK struct.py (2.8.6) | `4c4047357e36b671c3f754e7c0c6080f784ccd0aff72ce5259935a856a91912b` |
| Actual serializer caller | `5beb2de68d859e890dd37625adc45e9ac238e6b555e2134dcc5d662f621e5c80` |
| StepTron RJob wrapper | `bb691868e93b85748af02e5255204f3706ec56382457beb9612e66189574f647` |
| StepTron ResourceConfig | `0fc88ea9fd70ad08f69d76637f4e05c65309f80ce81b4ff933c3b0d0320d4d37` |
| Existing budget unit test | `60a5666d64334a7d6eb1327e3f9c3857d3afedbce6336575d6f6d77def4e9604` |
| Controller regression proposal | `3264c712c3d2110add8877a74b1e17742d8115116cf9679314d5c682fbed4795` |
| Production fix diff | `34275cbec9bdb7fcd4a1066ed4c050d795f96b343cf34333df90c35b56b9814c` |
| Unit fixture diff | `5c244483ca30a830e3915c9432a2bcf972f752ac5d6b4a3f58f937dd4caed965` |

## Changed paths and remaining blocker

The sole repository addition is this report: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/test_report_2026-12-07_dense_serialized_mount.md`.

All other additions are under `/data/ycfeng/tmp/dense-preparation-live-20261207/mount-fix-candidate/`:

- `after.json`
- `before.json`
- `candidate-final.log`
- `candidate-green.log`
- `check-progress.md`
- `integrity-final.json`
- `original-final-red.log`
- `original-red.log`
- `target_timing_admission.diff`
- `target_timing_admission.py`
- `test_serialized_mount.py`
- `test_target_timing_budget.diff`
- `verify_integrity.py`

`target_timing_admission.py` is the independent candidate; `target_timing_admission.diff` is the minimal production proposal; `test_target_timing_budget.diff` updates the existing fixture; `test_serialized_mount.py` is the real SDK regression proposal. The remaining files are local verification evidence. A check-progress self-check found D1–D7 clear and no S1–S6 defect for this requested slice; its checkpoint is scratch-only.

The active0GPUCPU/B4 broad source maps still pin the original admission bytes. The production blocker remains intentionally present while those readers retain their source freeze. The lead must verify reader release/source transition before applying either patch, run affected integration checks, and regenerate/reseal the four still-unexecuted Dense prepared plans and exact budgets/registry entries against the new source identity. No historical executed evidence may be relabelled. The candidate does not authorize editing active pins, and the existing approved plan cannot establish source admission for modified repository code. Actual Dense GPU preparation, subsequent strict/timing matrices, numerical acceptance and MG remain pending.


## Production fix and independent qualifier-closure disposition

The seven-line SDK annotation fix is now applied to target_timing_admission.py; submit_target_overlap_operands.py has the missing import os. The existing budget fixture now uses the actual SDK annotation. Independent reviewer Socrates inspected the actual diff and real SDK paths and reports noP1/P2. Its separate call-path review, including deferred calls, confirms neither production module is executed by the two running non-overlap qualifiers. The supplementary AGY recovery call timed out at360seconds with no report and was not repeated; this does not replace the original adopted ticket-design review. CC remains skipped/incomplete after provider safeguard_stop/frontier_llm.

Before editing, lead snapshotted15actual qualifier/wrapper/ring/plan paths at /data/ycfeng/tmp/phase-m-qualifier-closure-before-fixes-20261207.json. All15remain byte-identical after edits/resealing. The original broad maps are unchanged; each now records three external mismatches: resource approval table, admission validator and overlap submitter. Exact original/current digests and observation times are preserved in target_phase_m_qualifier_drift_20261207_minimal_fixes.json. Actual full content and terminal evidence are still required before report consumption. No wrapperPASS or freshrelease is asserted.

| Executed check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Production actualSDKregression, original approved allocation | Approvedsource/destination accepted;21mutations rejected | 4unittestmethods/22scenarios,0errors,0failures,0.106s | PASS |
| Actual overlapmain CLIbranches with mockedplatform | dry-run/submission/release reach their correctseams; noNameError or realclient/spawn | 3/3return0;budgetcalls0/1/0;execute1/1/0;release0/0/1;no realplatformcalls | PASS |
| Existingbudget+overlap testfiles | Inspect everyoutcome | 14passed/22failed in12.80s; all22failures have the exactsame missing historicalCP1receipt | PARTIAL; fixture prerequisitefailure |
| Pre-change source baseline control | Samehistoricalreceiptfailure beforetheseedits | One actualoverlaptest,sourcebytesfrom3b65768,1failedwithidenticalFileNotFoundError | Expectedbaselinefailure reproduced |
| Actualqualifierclosure | Preserve15paths | 15/15unchanged | PASS |
| FourunexecutedDenseplans/budgets | Samework/resource/caps;newsourcebinding;actualstagedadmission | 4/4check_planandrequire_staged_budgetPASS;1752pinseach | PASS |

The two-file pytest JUnit separately records9/9budgetnodes passing and5passingoverlapnodes;22overlapnodes stop at missing task/target_dense_te_cp1_native_inputs_submission_20261205cp1inputs.json before the changedCLIpath. Baseline verification loads only original source bytes into isolated Python module objects; no production file rollback, receipt invention, fixture mutation or test exclusion occurred. This does not qualify the blockedtests as passing.

Exact executed commands from the same worktree, CUDA_VISIBLE_DEVICES empty, PYTHONDONTWRITEBYTECODE=1, SIMULATOR_HARDWARE_TYPE=H800_SXM:

```sh
PYTHONPATH=$PWD/tests/integration/megatron_fidelity:/data/ycfeng/steptron \
/data/ycfeng/tmp/stepmind-env/bin/python -B \
/data/ycfeng/tmp/dense-preparation-live-20261207/mount-fix-candidate/test_serialized_mount.py

PYTHONPATH=$PWD/tests/integration/megatron_fidelity:/data/ycfeng/steptron \
/data/ycfeng/tmp/stepmind-env/bin/python -B \
/data/ycfeng/tmp/overlap-cli-import-20261207/validate_fixed_cli.py

PYTHONPATH=$PWD/tests/integration/megatron_fidelity:$PWD/tests/unit_tests/profiler \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q \
tests/unit_tests/profiler/test_target_timing_budget.py \
tests/unit_tests/profiler/test_target_overlap_operands.py \
--basetemp=/data/ycfeng/tmp/phase-m-minimal-fixes-20261207/fixtures \
--junitxml=/data/ycfeng/tmp/phase-m-minimal-fixes-20261207/junit.xml

PYTHONPATH=$PWD/tests/integration/megatron_fidelity:$PWD/tests/unit_tests/profiler \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
/data/ycfeng/tmp/phase-m-minimal-fixes-20261207/check_baseline.py

PYTHONPATH=$PWD/tests/integration/megatron_fidelity \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
/data/ycfeng/tmp/dense-preparation-live-20261207/prepare_budgets.py

PYTHONPATH=$PWD/tests/integration/megatron_fidelity \
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
/data/ycfeng/tmp/dense-preparation-live-20261207/reseal_mount_fix.py
```

ControllerPython3.10.6/BrainPP2.8.6;pytest/preparationPython3.12.13. Selectedlogs/JUnit/baseline source-loaderremain in the exactscratchpaths above;CLIresultis /data/ycfeng/tmp/overlap-cli-import-20261207/fixed-cli-result.json. ProductionactualSDKpost-reseallogis mount-fix-candidate/production-resealed.log. OriginalRED and independentcandidateGREEN remainunchanged.

All four finalDenseplan/receipt/businesspaths were absent before resealing. Priorunexecutedproposals/approvedbudgets are preserved in Git3b65768and exactscratchpre-mount-fix-approved/. Only admission.py and overlap submitter pins changed in the1752-entryplans; allotherworkloadfields and budgetresources/caps/attempts are identical. One firstresealassertion expected only admissiondrift and stopped before changing aplan; explicitcomparison found bothintendedfixes,then theexacttwo-pathassertionpassed. No resourceexpansion or historicalexecutedrecordrewriteoccurred. The unchangedbudgetregistrymechanism nowbinds these identities:

| Rank | CanonicalplanSHA256 | BudgetSHA256 |
| --- | --- | --- |
| 0 | `a1edf4fc62179280bdc91c1117bfe7b4ab42e5e5c7d8daffe64fd56455f150bd` | `f99af7e1519445d5caddc1a8c44e8eed775506d2565b4a5e2e9046fba3b47c93` |
| 1 | `caf70bb4ca722a7046e3f6fd2119d97559b79210c6c1818cefdf51781e24a868` | `3e752477b05c9263ac09cb93dcda604981a3e83aac458b3965b46bb01dee7454` |
| 2 | `704c024b01038e1147974954dd65440126328518f3e0a71bb9b187d53843635a` | `673b0bfdb6964da0ef24c363835b7d2d9ba95c75da03699805543e6127fd1d82` |
| 3 | `eeea5c9604f72bc0086490355b12486db3a10389d5d1501b5df751cea490fc2b` | `6162bedf0bb4d9bdb5f53394d2e62a1210bd21b88272536e707755e87fa00ac3` |

Actual Dense rank0 launch has entered the unchanged personal RJobBackend executor; no business/terminalPASS is inferred from launcherstart. 128formalbounds remain0/128. Numericalprediction/actual/errors are not produced by thesecontrollerchecks.
