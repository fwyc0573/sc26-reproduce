# Dense per-sample step comparison preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified comparison selection, fault rejection and real simulator subprocess execution; recorded pending formal inputs and Qwen command checks. |

## Change and acceptance

`tests/integration/megatron_fidelity/compare_old_dense_simulation.py` consumes the prepared formal input manifest and runs the existing simulator entry for every measured sample. The accepted 5/10/3 window produces 90 simulations: 30 each for event_on, event_on_nvtx and active_on_nvtx. Each simulation uses all four ranks and the existing analytical communication backend. A fresh subprocess prevents simulator state from carrying across samples.

The comparison selects only native trace-off controls. It recomputes the maximum rank wall time for each native step, matches repetition and ordinal, and rejects missing/duplicate ranks, incomplete windows, unsuccessful native work or absent trace files before running the simulator. Individual differences, within-run ranges and run medians remain available. Modes remain separate. The 10% bound is reported on the median comparison; individual sample differences and spread are retained for RCA. This report does not establish compute acceptance, profiler uncertainty or a matched timing pass.

The existing running capture and its source files were not modified.

## Environment and commands

Working directory: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-megatron-upgrade`.
Tests and simulator: `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, Python 3.12.13.
Syntax and command checks: `/usr/bin/python3`, Python 3.10.6; AST feature version 3.9.

```bash
PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/performance/test_dense_step_comparison.py tests/unit_tests/performance/test_dense_compute_comparison.py
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 tests/integration/megatron_fidelity/compare_old_dense_simulation.py --help
```

Syntax check executed `ast.parse(Path('tests/integration/megatron_fidelity/compare_old_dense_simulation.py').read_text(), feature_version=(3,9))` under `/usr/bin/python3`.

The subprocess integration check called `execute_step` with the previous saved trace directory `/data/ycfeng/tmp/megatron-active-compute-validation` and schedule `/data/ycfeng/tmp/megatron-dense-native-schedule-1113`. Environment: `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=/data/ycfeng/tmp`, `SIMULATOR_HARDWARE_TYPE=H800_SXM`. The exact executed subprocess argv, result and previous report path are recorded in `dense_step_comparison_integration_1113.json`. Output and log: `/data/ycfeng/tmp/megatron-dense-step-comparison-yd20e26y/integration_replay/repetition0_sample0/`.

## Observed results

| Check | Expectation | Observed | Result |
| --- | --- | --- | --- |
| Comparison regressions | Complete controls accepted; missing/mismatched evidence rejected; profiled native wall excluded | 22 passed in 0.40 seconds | PASS |
| Native reference selection fixture | Four rank times 100/101/102/103 ms select 103 ms; separate Nsight fixture at 999 ms excluded | All three trace modes select 103 ms | PASS |
| Separate mode verdicts | 120 vs 100 ms fails 10%; 100 vs 100 ms passes independently | 20 ms / 20% failure retained; other mode passes | PASS |
| Zero reference fixture | Relative difference undefined | null; does not pass threshold | PASS |
| Python 3.9 syntax and CLI import | Parse/help complete | Both exit 0 | PASS |
| Actual simulator subprocess | Reproduce previous simulator output, all four ranks complete | Predicted 257.52 ms; previous simulated value 257.52 ms; absolute difference 0 ms, relative difference 0% | PASS, integration only |

The integration reference is the prior simulator result, **not a native measurement**. The earlier trace predates formal strict capture. This result proves subprocess wiring, not 10% native accuracy.

## Qwen prerequisite check

Reused `tests/unit/test_qwen3_a3b_moe_overlap_script.py` through `runpy.run_path` and its `_run_script` torchrun stub. Executed the existing Qwen shell entry twice in distributed mode, with the two approved B topologies, `MODEL_PROFILE=smoke`, `NUM_MICBATCH=8`, `SEQ_LEN=256`, `MICRO_BATCH_SIZE=1`, `TRAIN_ITERS=2`, `DO_TRACE=False`, `OVERLAP_GRAD_REDUCE=0` and explicit GBS32/16. Temporary files: `/data/ycfeng/tmp/megatron-qwen-b-commands-*`.

`old_qwen_b_commands_1113.json` retains every environment override, exact resolved argv and expected option. Both commands select eight GPUs, PP2/EP2, BF16/TE, 12 layers, hidden1024, 32 experts and top-k4. TP1/DP4/GBS32 and TP2/DP2/GBS16 both resolve to eight microbatches. **PASS for command construction only.** Runtime, state/shape equivalence, routing and timing remain unverified. No Qwen GPU job was submitted.

## Formal experiment state and limits

Personal Python status at 09:57:37 HKT: `exp-1113-093713-924416` Running, creator i-fengyicheng, codesign, expected local NFS, zero restarts. Launcher63909 remains alive. At 10:01 HKT the cloud log showed at least five warmup and three measured steps for repetition0/rank0/off. Child Python does not use `-u`; buffered log lines are a completion lower bound and cannot establish a stall. No complete capture report exists yet. Strict replay reads and hashes native operands; that experimental work cannot be attributed to an original CMD defect.

Formal 48 captures/24 exports, native-matched compute differences and all 90 step comparisons remain pending. The already qualified unperturbed native median remains 302.472950891 ms. Its Nsight wall-time perturbation remains separate.
