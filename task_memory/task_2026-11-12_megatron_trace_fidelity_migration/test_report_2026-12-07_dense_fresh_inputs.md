# Ticket09 fresh Dense input preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Recorded isolated native producer/consumer integration, actual CPU argument qualification, SDK preflight, focused checks and baseline failures. |

## Intended behavior

Default Dense uses fresh `20261207flags1` native operands and CPU qualification throughout capture, replay, preparation and simulator validation. The producer retains the unnamed Dense command with explicit initial loss scale128. The native worker must observe real dataloader send/receive flags. Old1115fk/1115fo records remain unchanged and cannot supply these missing flags. Native release and CPU qualification freeze the same native submission, business and verifier bytes before replay preparation can proceed.

Source checkout: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-dense-inputs`. Source target: `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. The original consolidation checkout remains available unchanged for its TP and Qwen-overlap CPU owners.

## Actual CPU argument qualification — PASS

Command, from this checkout:

```bash
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /data/ycfeng/envs/megatron-core020-cu130/bin/python -B tests/integration/megatron_fidelity/prepare_target_overlap_cpu.py --case dense --temporary-directory /data/ycfeng/tmp/ticket09-dense-inputs-integration-20261207/arguments --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_operand_cpu_20261207flags1.json
```

Environment: Python3.12.13, Torch2.11.0+cu130, `CUDA_VISIBLE_DEVICES=''`, OMP/MKL/OpenBLAS threads1, `SIMULATOR_HARDWARE_TYPE=H800_SXM`, `PYTHONDONTWRITEBYTECODE=1`; PYTHONPATH contains the pinned target and this checkout/integration directory. TMPDIR is `/data/ycfeng/tmp/ticket09-dense-inputs-integration-20261207`. Mounted CUDA13 compatibility and nvidia runtime library paths match the existing native recipe. Exact environment/export command is preserved in the execution transcript; raw output is `arguments.log` under that scratch directory.

Expected: all four ranks prepare the same world4/TP1/PP2/EP1/CP1, FP16/local,32layers/hidden4096/FFN16384/seq256,15steps/four-microbatch argv, with explicit initial loss scale128. Actual:4/4 complete;1,661/1,661 source pins match, including the actual compiled dataset helper inventory. This prepare-only result does not record native flags and does not qualify actual native operands.

## Focused CPU regressions

All pytest commands use `/data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest`, `PYTHONDONTWRITEBYTECODE=1`, and `SIMULATOR_HARDWARE_TYPE=H800_SXM`; basetemp and JUnit paths are explicit below. No conda environment is activated.

| Check | Expected | Actual |
| --- | --- | --- |
| `tests/unit_tests/profiler/test_target_dense_preparation.py` | Current synthetic fixture binding passes actual release/hash checks; old missing flags refused |25 PASS/0 FAIL/0 ERROR/0 SKIP,162.54s. Log/JUnit: `/data/ycfeng/tmp/ticket09-dense-fresh-fixtures-20261207.Fpm6mC/{pytest.log,junit.xml}`. First run8PASS/17FAIL on0700test parent retained separately in `ticket09-dense-fresh-fixtures-20261207.A9dDDj`; fixed test-directory traversal permissions. |
| `tests/unit_tests/profiler/test_target_dense_timing_matrix.py -q -k 'mode_specific_counts or optimizer_reset_serialization or strict_command_checks or worker_fresh_processes or logical_rows'` | Actual Dense argv and pipeline tensor validation follow registered inputs |31 PASS,220 deselected,3.75s; `affected-matrix.log`/`affected-matrix-junit.xml` under the integration scratch directory. |
| `tests/unit_tests/profiler/test_target_overlap_operands.py -q -k 'qwen_non_overlap_registry or pinned_native_layout'` | Qwen routes remain identical; pinned native audit check passes |2 PASS,25 deselected,7.87s; `producer2.log`/`producer2-junit.xml` under the integration scratch directory. |

The first full matrix run exposed a remaining production `pipeline_tensor()` read of ORIGINAL; it now reads registered native business via `operand_evidence()` and validates the actual argv. The second full matrix run had40FAIL/211PASS; exact unchanged-source consolidation control had39FAIL/212PASS. The one additional failure was a historical byte-identity assertion that prohibited the intentional fresh Dense input paths; it was updated to allow exactly these path changes, and its affected test now passes. The39 baseline failures concern existing historical mount mocks; their original node identities and errors remain in `baseline-matrix.log`/JUnit. No all-green full-suite result is claimed.

The selected original producer control had2FAIL/2PASS: the same two failures in both checkouts are the missing historical CP1 `20261205cp1inputs` recipe receipt. The initial changed check additionally rejected the intentional Dense marker change. Dense fresh identities now have their own registry regression; the byte-identity regression remains for unchanged Qwen cases. No historical receipt was fabricated.

## Real SDK and exact budget preflight — PASS

One existing native planner call generated the actual4H800/32CPU/256GB proposal with1,848 matching source pins. The existing budget schema seals105minutes,2TiB,one attempt and no replacement as spending allowances. They are not measured performance bounds. Prepared plan, exact budget, CPU report and SDK preflight are retained in this task directory:

- `target_dense_operand_20261207flags1_plan_prepared.json`
- `resource_budget_dense_operands_20261207flags1.json`
- `target_dense_operand_cpu_20261207flags1.json`
- `target_dense_native_sdk_preflight_20261207flags1.json`

Controller: `/data/ycfeng/tmp/stepmind-env/bin/python`, Python3.10.6/brainpp2.8.6. Exact scripts: `/data/ycfeng/tmp/ticket09-dense-inputs-integration-20261207/{seal_native.py,verify_native_sdk.py}`. The latter uses real ResourceConfig iteration, RJob serialization, `require_staged_budget()`, `verify_staged_config()` and `verify_staged_serialized_resources()`. Both explicit codesign and SDK tenant mounts match serialization. Only the personal codesign cloud subtree will be accessed by the workload.

Five old registry paths in this isolated checkout point to its existing same-byte local budget copies, preserving all original SHA256 values. One new exact Dense budget entry is added through the unchanged registry. This does not reset used reservations. The registry module is excluded from the native source freeze. SSH read-only storage preflight confirmed the fresh cloud destination absent and72,507,122,388,992 bytes available on the mounted cloud filesystem at observation time.

## Verification boundary

No actual fresh Dense native capture, CPU operand reconstruction, strict replay, numerical or formal timing result is established by this report. All predicted/actual timing comparisons and absolute/relative errors are undefined. Ticket09 remains in-progress; Ticket10 and MG gates are unchanged. Live admission, real owner identity, actual worker devices, business completeness, terminal state and source release are checked separately by the existing executor.

## Completed fixture cleanup

The seven completed matrix/producer fixture directories were removed after ownership, command-line, process-FD and lsof reference checks. Removed allocated bytes: 34508800; observed free-space increase: 33423360. 113 unreadable process-FD directories limit the observation. Original, baseline and final logs/JUnit, current CPU argument outputs, source plans, budgets and active launchers remain. Exact script/receipt: `/data/ycfeng/tmp/ticket09-dense-inputs-integration-20261207/{cleanup_completed_fixtures.py,completed-fixture-cleanup.json}`. No RJob was stopped.

## Independent integration disposition

`review_2026-12-07_dense_fresh_inputs.md` records0P1/0P2 across the8production modules and the same-input writer/reader/release path. The fresh Dense registry regression and4native-argv/refusal nodes passed5/5 under Python3.12.13/pytest8.4.1. Commit8cc093457cb028c3e425d7f885b989cf2fb546c1 contains only that test change; the original invocation did not retain raw stdout, and its later exported result is explicitly labelled as such. Existing independent+AGY vertical-plan corrections remain adopted; CC remains skipped/incomplete after provider safeguard_stop, with no retry or route change.
