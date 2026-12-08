# Historical Phase M strict artifact recovery

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Adjudicated completed AGY review, retested recovery and independently checked retained record digests. |
| 2026-12-08 | Recorded one successful 0GPU raw-artifact recovery for three original strict diagnostics, exact runtime and source bindings, fault injection, preservation checks and verification limits. |

The bounded MAINLINE09/10 sidecar is complete. All nine original raw artifacts match the hashes published by their original workers. The existing strict semantic validator passes all fifteen recorded steps for each rank0 diagnostic. The original twelve plan/receipt/report/journal files remain byte-for-byte unchanged. This recovery does not release an original owner or establish formal numerical or timing acceptance.

## Scope and diagnosis

The original jobs are Expert `exp-1207-161329-941694`, TP `exp-1207-161848-832997`, and Qwen-overlap `exp-1207-162022-977525`. Their successful GPU children were not rerun. No jobs were stopped. No CC or AGY review was invoked. Changes are limited to the new verifier, focused tests, this recovery evidence directory and task-specific scratch. Shared production modules, progress.md and tickets were not edited by this sidecar. Commit and push are left to the lead.

The three earlier recovery launch logs show failure before cloud artifact readback: missing mounted interpreter, an unnecessary StepMind import failing on loguru, then another missing interpreter. The old standalone script checked local business/receipt data and did not read cloud raw artifacts; its artifact-verification claim was not reused. An incomplete recovery mount/runtime is the supported operational hypothesis, rather than a new failure in the original GPU workload. The exact earlier recovery mount payloads were not available in those logs, so the mount cause is not represented as a proven historical fact.

The successful original receipts consistently record `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13, the fixed image below, and a complete `/data/ycfeng` source mount. Host preflight verified that the interpreter resolves to `/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12` and that the existing semantic imports work without importing the platform SDK into the worker verifier.

## Commands and environment

Working directory for code and tests:

```text
/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
```

Host/worker verifier Python: 3.12.13, absolute interpreter above; pytest 8.4.1. Local SDK launcher: `/data/ycfeng/tmp/stepmind-env/bin/python`, Python 3.10.6, brainpp 2.8.6. No conda activation or worker package installation was used.

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B tests/integration/megatron_fidelity/verify_phase_m_strict_artifacts.py --preflight --output-directory task_memory/task_2026-11-12_megatron_trace_fidelity_migration/phase_m_strict_artifact_recovery_20261208
/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q tests/unit_tests/profiler/test_phase_m_strict_artifacts.py --basetemp=/data/ycfeng/tmp/phase-m-strict-artifact-recovery-20261208/pytest
bash -c 'set -euo pipefail; source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh; "$STEPMIND_PYTHON" -B -u /data/ycfeng/tmp/phase-m-strict-artifact-recovery-20261208/launch.py'
bash -c 'set -euo pipefail; source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh; "$STEPMIND_PYTHON" -B -u /data/ycfeng/tmp/phase-m-strict-artifact-recovery-20261208/launch.py --submit'
```

The complete frozen worker shell recipe and argv are in `sdk_preflight.json`, field `command`. The verifier receives the exact preflight path and SHA256 `d1621364256829d253673767e351add1b2c840036cd1a4d4cdd3dcba7467f96a`. The preflight pins the six actually imported local verifier modules. Their hashes match before submission and at both ends of worker validation.

The first SDK dry-run failed on an incorrect local assertion key, `quotagroup`; no job was created. Reading the existing SDK constant established `quotagroup.brainpp.cn/quotagroup`. The corrected dry-run passed. Only one recovery job was submitted, without changing interpreter or dependencies between launches.

## Actual platform execution

| Property | Observed value |
| --- | --- |
| RJob | exp-1208-105613-156565 |
| UID | f77b77c4-349c-446d-b63a-e1ae7e8fda8d |
| Launcher tool session | 98149, exited 0 after terminal verification |
| Creator | i-fengyicheng |
| Replica | exp-1208-105613-156565-cfcd2084 |
| Node | cpu-0121.host.platform.shaipower.com |
| Resources | 0GPU, 4CPU, 16000Mi memory, one replica, codesign |
| Source mount | 100.96.128.195:/data/ycfeng:/data/ycfeng |
| Personal cloud | juicefs+s3://oss.i.shaipower.com/codesign-exp:/mnt/codesign-exp; reads confined to /mnt/codesign-exp/ycfeng |
| Image | hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4 |
| Container window | 2026-12-08T02:56:22Z through 2026-12-08T02:56:25Z, or 10:56:22–10:56:25 Asia/Hong_Kong |
| Terminal | Succeeded, exit0, restart0 |

The SDK-required tenant mount is declared, but this verifier performs no tenant-volume reads or writes. The launcher remained alive until the terminal and output checks finished. Its backend exit stop callback was unregistered after terminal success so exiting the completed launcher did not issue a stop request. GPU-specific initialization and nvidia-smi were not applicable to the zero-GPU CPU worker.

## Acceptance and results

| Check | Expected | Actual | Verdict |
| --- | --- | --- | --- |
| Original identity | Exact three owner/case/marker/rank/unit bindings; plan hashes agree across receipt/report/journal | All three agree | PASS |
| Frozen raw artifact paths and SHA256 | Three exact cloud files per original row; all hashes equal original worker-published refs | 9/9 match | PASS |
| Strict semantic revalidation | Existing `_semantic_facts` calls existing `strict_verdict`, compares raw business with original strict_business and audit window | All three pass; steps 0–14 on rank0 | PASS |
| Source disclosure | Preserve old pins; disclose current drift; keep current verifier sources stable | 15 changed local harness files per historical manifest; six verifier module hashes stable | PASS |
| Record preservation | Original plan, receipt, report and journal bytes unchanged | 12/12 hashes unchanged after terminal; all three original freeze_released values remain false | PASS |
| Fault injection | Corrupt/missing artifact, invalid semantic audit, changed original and cloud symlink escape are refused; source drift is disclosed | 9 passed in 0.22s | PASS |
| Actual runtime and terminal | Personal creator, exact local mount/image, no GPU, successful unrestarted container, passing output | All verified from actual new owner | PASS |

Each artifact recovery JSON includes exact original path/SHA256 references, the three raw artifact paths/hashes/sizes, the strict window, current-versus-original source drift, and the original host release error. The original workers published hashes without byte counts; recovered sizes are current observations, not retroactive original publications. No worker validation summary was synthesized for any original owner.

## Evidence

All paths in this section are relative to this directory:

- `preflight.json`, `sdk_preflight.json`: input bindings, six verifier source pins, original runtime/recipe and actual SDK serialization preflight.
- `created_job.json`, `terminal_readback.json`: one recovery owner, actual creator/NFS/resources/image and terminal container evidence.
- `expert_replicas_artifact_recovery.json`, `tensor_parallel_artifact_recovery.json`, `expert_replicas_overlap_artifact_recovery.json`: per-original raw artifact and semantic results.
- `artifact_verification.json`: new diagnostic recovery run report, binding all three result files and preflight/source hashes. This is not an original owner validation summary.
- `original_records_preservation.json`: twelve original file digests checked after terminal.
- `pytest.log`, `preflight.log`, `sdk-preflight-corrected.log`, `launcher.log`: selected execution evidence.
- `worker.log`, `worker_log_readback.json`: immediate exact-replica log read returned no messages; the empty response does not establish absent worker execution. The bound output files and platform terminal provide the actual business evidence.
- `check_progress_2026-12-08_strict_artifact_recovery.md`: bounded route self-check.

Scratch remains confined to `/data/ycfeng/tmp/phase-m-strict-artifact-recovery-20261208`. Earlier failed launch logs and historical evidence were preserved.

## Verification limits

All new recovery results have `formal_eligible=false`; original receipts retain `freeze_released=false`. The validator used current code with explicitly disclosed historical source drift. This proves readback integrity and the existing strict state contract for these historical rank0 diagnostics only. It does not provide current-source all-rank qualification, measured operational bounds, 5/10/3 timing comparison, simulator accuracy, MG or Phase C acceptance. No simulation prediction or actual timing accuracy comparison was performed, so predicted/actual timing errors are not applicable. The original owner terminal status is cited from stored original receipts, not a new live query of the old jobs.

## Independent review and publication disposition

AGY reviewed the original verifier and its evidence in read-only plan mode (review completed 11:08 HKT, exit 0; exact report and prompt in `/data/ycfeng/tmp/phase-m-recovery-review-20261208/`). Its scope covered the verifier, nine fault-injection checks, the three recovered result files, terminal readback and original-record preservation. It found no blocking issue. One low-severity finding is confirmed at `verify_phase_m_strict_artifacts.py:198`: the exception path reports `original_freeze_released=false` even if validation failed before reading the receipt. That field on a **failed** recovery is not evidence of owner state. All three real cases took the success path, which reads the original release bit; original receipts independently still say false. This frozen historical validator is retained unchanged.

Lead verification: the original twelve record digests, preflight digest and three result-file digests matched. The targeted command `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest --noconftest -p no:cacheprovider -q --basetemp=/data/ycfeng/tmp/dense-release-20261208.JtsjofE2/recovery_tests tests/unit_tests/profiler/test_phase_m_strict_artifacts.py` passed all 9 tests. No original worker was rerun. The AGY reviewer checked retained evidence locally and did not independently reopen the cloud payloads. These facts do not establish a formal release or numerical result.
