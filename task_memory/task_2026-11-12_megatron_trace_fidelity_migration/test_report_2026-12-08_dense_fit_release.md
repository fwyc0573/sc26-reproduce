# Dense capture release on the submission host

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Verified original capture reads from the submission host, changed-byte refusal, and unbound GPU reservation handling. |

The frozen Dense CPU worktree remains unchanged. These checks use the separate `phase-m-dense-fit-release` checkout rooted at `280e919`, the same native capture sources, and the registered personal task directory on the cloud volume. This is CPU preparation for a budget decision. No new GPU job or timing measurement took place.

**Observed problem and verification.** `release_fit` and `released_fit` must independently reread the original worker output; the submission host has no `/mnt/codesign-exp` mount. For all four real `20261119zzdj` rank business files, `target_dense_timing_matrix.verify_hashes` returned false locally. With `DENSE_CAPTURE_SSH_ROOT=i-fengyicheng@shai-ycfeng:/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112`, the same four expected digests matched bytes read at the personal mount. Replacing one expected SHA-256 with all zeros was refused. Only filenames and checksums cross SSH; the reader verifies its effective account and root, and requires every file to resolve inside that root. Local worker-side validation still reads the original mounted files. Four historical digest matches establish that this read path works; they do not attest to future captures. The all-rank simulator analysis still requires a filesystem with the capture bytes mounted.

Run on `kun-workspace-vgen2`, `S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT`. `PYTHONPATH=tests/integration/megatron_fidelity /usr/bin/python3 -B $S/fit-historical-check.py actual` (3.10.6; selected remote interpreter 3.12.3) produced the real hash comparisons in `$S/fit-host-{before,after}.log`. Tests used `CUDA_VISIBLE_DEVICES='' TMPDIR=/data/ycfeng/tmp PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -B -m pytest -q` (3.12.13). All `--basetemp` paths were under `$S`:

| Command following `pytest -q` | Expected and observed |
| --- | --- |
| `--basetemp=$S/fit-release-regression tests/unit_tests/profiler/test_target_dense_preparation.py -k 'release_requires_live_zero_restart_owner or released_capture_artifact_mutations or actual_all_rank or fresh_plans'` | PASS: 5 passed, 25 deselected, 172.39 s; one existing simulator invalid-escape warning. Complete local simulation and all-rank admission remain covered. |
| `--basetemp=$S/fit-two-views tests/unit_tests/profiler/test_target_dense_preparation.py::test_fit_release_reads_original_capture_files_on_selected_mount` | PASS: 1. Same plan and seven worker artifacts, two distinct filesystem views; original host read fails, altered profile fails, no receipt on failure, correct bytes release and reopen. The remote Python command ran against a separate local directory in this regression; the four checks above used the actual SSH mount. |
| `--basetemp=$S/fit-accounting tests/unit_tests/profiler/test_target_dense_timing_matrix.py -k 'receipt_accounting_skips_terminal or worktree_gpu_inventory or unbound_task_job'` | PASS: 11 passed, 267 deselected, 0.36 s. A sibling pre-submission GPU reservation without a platform name now blocks admission and leaves the aggregate unknown; historical records without a reservation remain distinct. |

A non-repository `--task` directory is not a supported GPU budget owner: `_registered_budgets()` requires every pinned budget document under the selected task. Decisions use the registered `trace-fidelity-cp2-consolidation` task directory, not an external scratch root. Stop and inspect an unresolved reservation before any new allocation. Formal timing cells: zero; predicted/actual errors are unavailable.
