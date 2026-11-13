# Original Dense first-repetition compute diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded the approved stop, retained18captures/8exports and truthful incomplete original coverage. |
| 2026-11-13 | Inspected all four ranks in the completed original repetition and prepared an approval-dependent resource route. |

## Scope and result

The original baseline has completed repetition 0: 16 captures and8 Nsight exports, four logical ranks times off/on/NVTX-only/on+NVTX. Each capture has5 warmup and10 measured complete steps. This diagnostic reuses the formal trace and launch-attribution functions but does not pass an unfinished matrix through formal validation. Its selected report sets `formal_acceptance_complete=false`; the original three-repetition matrix of 48 captures and 24 exports remains incomplete.

All 80 measured Nsight samples are qualified, with zero unknown or unclassified compute activities. All 32 individual total/forward/backward/optimizer comparisons, four ranks × two observed modes, differ from native GPU-active references by at most 0.287120750%. Original unprofiled CMD totals instead contain59–74 seconds per step, including strict replay inside gradient finalization. These observations support the existing replay-contamination RCA; they do not prove an ordinary forward/backward timer defect or complete corrected fidelity acceptance.

## Commands and environment

CPU preparation and import used Python3.12.13 at `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`; Python3.9 AST parsing used `/usr/bin/python3` 3.10.6. Direct calls to the actual `validate_controls` and diagnostic `inspect` reject the incomplete formal matrix, unfinished repetition1 and out-of-range repetition3. All three guards PASS. No persistent synthetic test suite was added.

Launcher and exact worker command:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-completed-repetition-launch-1113a.py
/opt/conda/envs/megatron_env/bin/python -u /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-timing/tests/integration/megatron_fidelity/inspect_dense_completed_repetition.py --fake-controls /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_formal_fake_1113a.json --native-compute /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-timing/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_native_scoped_compute_1113b.json --repetition 0 --output /mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_diagnostic_1113a.json --local-report /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-replay-timing/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/old_dense_original_repetition0_1113a.json
```

Actual worker Python: `3.9.18 | packaged by conda-forge | (main, Dec 23 2023, 16:33:10) `. RJob `exp-1113-150117-988112`, creator `i-fengyicheng`, codesign, **0 GPUs / 8 CPUs / 32 GB**. Node 0221 is distinct from the live Dense measurement node 0301. Platform and replica Succeeded; container exit 0 / restart 0. Pinned company image and current-host NFS mount match the submission receipt. Launcher session 64561 completed. Log: `/data/ycfeng/tmp/megatron-dense-completed-repetition-launch-1113a.log`. This run reads existing observations; it does not collect new timing samples.

Selected evidence: `old_dense_original_repetition0_1113a.json`. Submission, source/query identity and terminal evidence: `old_dense_original_repetition0_submission_1113a.json`. The query reused `trace_totals`, `summarize_step`, `aggregate_runs` and `difference`; production timer, simulator, trace schema and the frozen capture source were unchanged.

Raw evidence:

```text
/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_diagnostic_1113a.json
```

Raw report SHA256: `cff2afe1cdb9df018a08d9facb736dafd3fa6b679e17f59afc56fcf519440c6e`. Temporary read-only recovery: `/data/ycfeng/tmp/megatron-dense-original-repetition0-raw-1113a.json`.

Exact recovery command, redirected to that temporary file:

```bash
ssh -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng 'test "$(id -un)" = i-fengyicheng && timeout 60s cat /mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/old_dense_formal_fake_1113a/repetition0_diagnostic_1113a.json'
```

Independent CPU checks using `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -` compared the selected and raw objects, all 160 sample identities, all 80 GPU qualification records, every complete-step/phase median, absolute and relative differences, trace-phase sums and the unchanged query hash. All PASS. The unchanged formal validator still rejects the actual incomplete controls. Relative errors are defined here because all native phase references are nonzero.

## GPU-active comparisons

Native values are medians of run medians from the three completed native Nsight repetitions. Fake values cover only repetition 0. Each total is formed from the complete-step active interval union; phase totals are formed independently. The phase grouping sums the same existing coarse forward/backward/optimizer work, with no change to simulator operation granularity. No rank or phase average hides a failure.

| Rank | Phase | Native active ms | Fake CMD-off active ms | Absolute ms | Relative % | Fake CMD-on active ms | Absolute ms | Relative % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | total | 167.523414 | 167.632080 | 0.108666 | 0.064866 | 167.707217 | 0.183804 | 0.109718 |
| 0 | forward | 20.638433 | 20.673253 | 0.034820 | 0.168714 | 20.658347 | 0.019914 | 0.096487 |
| 0 | backward | 58.245410 | 58.299348 | 0.053939 | 0.092606 | 58.312373 | 0.066963 | 0.114968 |
| 0 | optimizer | 88.633183 | 88.629582 | 0.003601 | 0.004063 | 88.702843 | 0.069660 | 0.078594 |
| 1 | total | 167.627303 | 167.813650 | 0.186347 | 0.111167 | 167.731524 | 0.104221 | 0.062174 |
| 1 | forward | 20.651590 | 20.710885 | 0.059295 | 0.287121 | 20.695524 | 0.043934 | 0.212737 |
| 1 | backward | 58.322692 | 58.402120 | 0.079428 | 0.136188 | 58.420828 | 0.098136 | 0.168265 |
| 1 | optimizer | 88.663959 | 88.706068 | 0.042108 | 0.047492 | 88.638192 | 0.025768 | 0.029062 |
| 2 | total | 167.754436 | 168.044366 | 0.289930 | 0.172830 | 168.050730 | 0.296294 | 0.176624 |
| 2 | forward | 22.309541 | 22.356212 | 0.046670 | 0.209195 | 22.366293 | 0.056752 | 0.254387 |
| 2 | backward | 57.418669 | 57.559437 | 0.140769 | 0.245162 | 57.563840 | 0.145172 | 0.252831 |
| 2 | optimizer | 88.056129 | 88.134676 | 0.078547 | 0.089201 | 88.127828 | 0.071699 | 0.081424 |
| 3 | total | 168.047576 | 168.095017 | 0.047441 | 0.028231 | 167.958392 | 0.089185 | 0.053071 |
| 3 | forward | 22.363202 | 22.383529 | 0.020326 | 0.090890 | 22.355984 | 0.007218 | 0.032276 |
| 3 | backward | 57.600205 | 57.573827 | 0.026378 | 0.045794 | 57.533465 | 0.066741 | 0.115869 |
| 3 | optimizer | 88.072587 | 88.115054 | 0.042467 | 0.048218 | 88.049968 | 0.022619 | 0.025683 |

PASS for this diagnostic's qualified activity and observed numerical comparisons. **Formal compute acceptance remains pending:** fake repetitions1/2, observer uncertainty and corrected/migrated controls are absent from this result.

## Original coarse CMD diagnostics

The following unprofiled trace-on values are original CMD elapsed spans, compared with the stated native GPU-active reference. They are different quantities, so the differences must not all be interpreted as timer defects. Explicit replay and normal launch gaps must be diagnosed separately. Both timed modes and their individual command medians remain in the selected JSON.

| Rank | Phase | Native active ms | Original CMD elapsed ms | Absolute difference ms | Relative difference % |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | total | 167.523414 | 59235.250000 | 59067.726587 | 35259.385749 |
| 0 | forward | 20.638433 | 65.715000 | 45.076567 | 218.410802 |
| 0 | backward | 58.245410 | 59080.860000 | 59022.614591 | 101334.362823 |
| 0 | optimizer | 88.633183 | 89.495000 | 0.861818 | 0.972342 |
| 1 | total | 167.627303 | 74241.975000 | 74074.347697 | 44189.906042 |
| 1 | forward | 20.651590 | 70.680000 | 50.028410 | 242.249677 |
| 1 | backward | 58.322692 | 74080.375000 | 74022.052309 | 126918.100665 |
| 1 | optimizer | 88.663959 | 91.010000 | 2.346041 | 2.645992 |
| 2 | total | 167.754436 | 63913.905000 | 63746.150564 | 37999.681012 |
| 2 | forward | 22.309541 | 69.270000 | 46.960459 | 210.494958 |
| 2 | backward | 57.418669 | 63757.705000 | 63700.286331 | 110940.026991 |
| 2 | optimizer | 88.056129 | 90.690000 | 2.633871 | 2.991127 |
| 3 | total | 168.047576 | 61296.425000 | 61128.377424 | 36375.637600 |
| 3 | forward | 22.363202 | 68.595000 | 46.231797 | 206.731560 |
| 3 | backward | 57.600205 | 61139.120000 | 61081.519795 | 106043.927786 |
| 3 | optimizer | 88.072587 | 90.125000 | 2.052413 | 2.330365 |

FAIL against the active-compute 5% bound for original total/F/B, as expected from the preserved contaminated baseline. The actual GPU-active comparisons show no corresponding increase in GPU computation. Existing evidence in `test_report_2026-11-13_replay_timing.md` demonstrates the explicit replay cause and isolated timer correction: raw rank0 finalization 59012.22 ms versus corrected 4.81 ms. That correction has already passed CPU and H800 tests; it still leaves normal elapsed–active differences and full-matrix validation unresolved. `test_report_2026-11-13_dense_forward_gap.md` shows comparable profiled forward gaps in native and fake CMD-off, with no interior synchronization calls. No scaling factor or subtraction of ordinary gaps is justified by this report.

## Wall time, remaining coverage and route proposal

The 160 measured fake samples cumulatively spent **3.387453672 hours of wall time**, excluding warmup, model startup and exports. Per-rank off/on wall medians are below. These include replay I/O and cannot measure instrumentation perturbation or predict real step time.

| Rank | Fake off wall median ms | Fake on wall median ms |
| --- | ---: | ---: |
| 0 | 121172.958780 | 63239.309369 |
| 1 | 69679.571221 | 78570.782668 |
| 2 | 126025.600937 | 68286.984743 |
| 3 | 65586.925322 | 65567.725200 |

The unperturbed real distributed step's three run medians are 302.472950891 / 304.567497224 / 297.405431047 ms; the median is 302.472950891 ms. These were recomputed through the existing `summarize_ranks` from native trace-off samples. No simulator step result is claimed; the existing 90 comparison chain still waits for the complete original matrix.

**Candidate route, pending explicit user approval:** preserve the complete first original repetition and all partial later evidence; stop only `exp-1113-093713-924416`; retain its actual Stopped status and incomplete three-repetition coverage; then use the already prepared native Qwen work audit with 8 H800 GPUs, 64 CPUs, and 256 GB for both accepted cases. This prioritizes the missing real MoE values/gradients instead of further polluted baseline repetitions. Corrected/migrated acceptance retains5 warmup/10 measured/3 independent repetitions, 5% compute and 10% step bounds. No B resource or A scope change is proposed.

Stop preflight, read-only only:

```bash
bash /data/ycfeng/steptron/playground/users/ycfeng/tools/rjob_stop.sh --creator i-fengyicheng --reason 'Proposed only: preserve the completed original Dense repetition and release its H800 for the prepared native Qwen audit after explicit user approval.' --dry-run exp-1113-093713-924416
```

PASS: exact name, creator `i-fengyicheng`, codesign, phaseRunning. The output action is`dry-run`, not a stop request. Receipt: `/data/ycfeng/tmp/megatron-dense-stop-proposal-dry-run-1113a.json`.

Prepared candidate launcher: `/data/ycfeng/tmp/megatron-qwen-native-work-after-approved-baseline-stop-1113a.py`; dry-run `/data/ycfeng/tmp/megatron-qwen-native-work-after-approved-baseline-stop-dry-run-1113a.json`. It preserves the existing native command and checks explicit approval, archived partial-baseline evidence, the original unsubmitted native owner's failed terminal receipt, actual Dense Stopped, all Dense containers terminated and both corrected dependencies Succeeded. It creates no success marker for the stopped baseline. Python3.9 grammar and command dry-run PASS. Executing its actual prerequisite path with approval absent returns the expected FileNotFoundError before receipt creation or submission; log `/data/ycfeng/tmp/megatron-qwen-native-work-after-approved-stop-guard-1113a.log`. No replacement native owner was started and no GPU stop was performed.

Authorization remains pending because the user previously instructed retention of the current Dense run and supplied approval requirements for external job control. The live original Dense source/launcher, original simulator waiter and native waiter remain in place until that decision.


## Approved stop and final retained original coverage

The user approved the concrete stop/native continuation proposal with `continue`. The prescribed stop request for onlyexp-1113-093713-924416 was accepted15:37:54HKT. Incident-bound worker exit is15:42:57HKT; replicaStopped finish15:47:53 and RJobStopped finish15:47:56. The original Dense and simulator owners exited with their actual dependency failures. Selected coverage `old_dense_baseline_retained_coverage_1113a.json` preserves18completed captures and8exports, including all16/8 from repetition0 and two additional rank0 controls from repetition1. No original formal validator or completion flag was changed.

The corrected/migrated protocol remains5warmup/10measured/3repetitions with5%compute/10%step. Stopping this contaminated original baseline does not complete those criteria.
