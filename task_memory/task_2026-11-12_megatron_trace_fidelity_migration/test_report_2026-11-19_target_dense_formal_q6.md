# Target Dense GPT Formal Q6 Report (core_v0.20.0)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-20 | Published completed Dense GPT formal Q6 verification report (`20261120formalq6_v2`: `48/48` compute cells PASS `<= 5%`, `3/3` formal `event_on` step repetitions PASS `<= 10%`, `360/360` native and fake rank-samples attribution-qualified with zero unexplained GPU activities, and two-way backward breakout). |

## Summary verdict

Formal Q6 verification of Dense GPT-6.7B (4 GPUs: `TP=1, PP=2, DP=2`, `micro_batch_size=1`, `global_batch_size=8`, `4` microbatches) against real distributed `core_v0.20.0` training **PASSES** across all accepted per-case, per-rank, per-phase, and per-repetition rules (`q6_complete=True`, `q6_passed=True`, `native_compute_qualified=True`, `simulation_failures=[]`):

- **Attribution qualification (`360/360` measured rank-samples qualified, `0` post-policy unexplained):** All `120/120` native rank-samples (`native_dw`), `120/120` fake Nsight-only samples (`fake_nvtx`), and `120/120` fake dual-profile samples (`fake_on_nvtx`) satisfy exact provenance counts under separate native (8 groups) and fake (`target_dense_fake_residual_policy_20261120.json`, 9 groups) policies, with `0` orphan correlations across all 9 repetitions (`3` native + `3` fake `nvtx` + `3` fake `on_nvtx`).
- **Compute GPU-active accuracy (`48/48 PASS` at `<= 5.00%`):** Across all `3` repetitions × `4` ranks × `{total, forward, backward, optimizer}`, every cell passes without cancellation, trimming, scaling, or fallback. Worst relative error is `1.499494%` (`rep=0, rank=2, forward`: `17.338721 ms` predicted vs `17.602672 ms` native actual); worst backward error is `1.162660%` (`rep=0, rank=3`); worst optimizer error is `0.337589%` (`rep=0, rank=3`); worst compute total error is `0.360514%` (`rep=0, rank=0`).
- **End-to-end step simulation (`3/3 PASS` at `<= 10.00%`):** Formal `event_on` simulation against unprofiled native `off` reference `ac` (`369.200800 / 361.770470 / 367.852308 ms`; 3-rep descriptive median `367.852308 ms`) achieves:
  - `repetition 0`: `390.340000 ms` vs `369.200800 ms` (abs `21.139200 ms`, rel `5.725665%`, **PASS**, `0/10` individual steps `> 10%`)
  - `repetition 1`: `395.645000 ms` vs `361.770470 ms` (abs `33.874530 ms`, rel `9.363542%`, **PASS**, `1/10` individual steps `> 10%`)
  - `repetition 2`: `385.500000 ms` vs `367.852308 ms` (abs `17.647692 ms`, rel `4.797494%`, **PASS**, `1/10` individual steps `> 10%`)
  - 3-rep descriptive summary (`descriptive_only=True`): `390.340000 ms` vs `367.852308 ms` (abs `22.487692 ms`, rel `6.113239%`, `PASS`).

## Environment, commands, and execution receipts

- **Repository / commits:** branch `trace-fidelity-target-reductions`, pinned upstream target `/data/ycfeng/tmp/megatron-target-685fb8b` (`core_v0.20.0`, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`); Qwen formal preparation merged at `eb2470e`, coalesced `dp_allreduce` attribution fix + fake residual policy committed at `fdaea6f`, Q6 launcher relative-path resolution fix committed at `26fc267`.
- **Execution environment:** Company image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`; container/analysis Python `3.12.13 (main, May 10 2026, 19:30:01) [Clang 22.1.3 ]`; StepMind host launcher `/data/ycfeng/tmp/stepmind-env/bin/python` (`Python 3.10.6`, `STEPMIND_BACKEND=rjob`, creator `i-fengyicheng`).
- **Protocol:** `5` warmup + `10` measured steps × `3` repetitions; `preserve_all_samples=True`, `trimming=False`, `scaling=False`, `compute_error_limit=0.05`, `simulated_step_error_limit=0.10`.
- **Cloud artifacts:**
  - Native trace-off reference: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_off_20261118ac`
  - Native NVTX reference: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_native_nvtx_20261119dw`
  - Fake matrix `20261119formal2`: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_timing_20261119formal2`
  - Formal Q6 `20261120formalq6_v2`: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_q6_20261120formalq6_v2`

Exact submission and analysis commands:

```bash
export KUBEBRAIN_WORKSPACE_NAME=ws-7fb014dfb4e3d7fe KUBEBRAIN_NAMESPACE=shai-core KUBEBRAIN_CLUSTER_ENTRY=https://platform.shaipower.com
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export STEPMIND_BACKEND=rjob

# 4x 1-H800 fake matrix 20261119formal2 (ranks 0..3 on distinct nodes)
/data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py \
  --matrix /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_timing_plan_20261119formal2.json \
  --rank <0|1|2|3>

# Release each rank after container completion
/data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/release_target_dense_timing_matrix.py \
  --rank <0|1|2|3> --owner-exit-code 0

# 0-GPU CPU native attribution qualification check
/data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py \
  --kind native --marker 20261120nativeq6

# 0-GPU CPU formal Q6 evaluation (v2 after resolving relative policy paths in 26fc267)
/data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py \
  --kind formal --marker 20261120formalq6_v2 \
  --fake-residual-policy task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_fake_residual_policy_20261120.json
```

RJob execution and release audit across all jobs in this verification chain:

| Role | Job ID | Node | Resources | Terminal / Exits / Restarts | Window (UTC) | Source / Release Integrity |
| --- | --- | --- | --- | --- | --- | --- |
| `formal2` rank 0 | `exp-1119-202327-672382` | `gpu-h800-0042.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-19T12:23:48Z` – `15:54:14Z` | 1,678 sources `unchanged=True`, `matrix_unchanged=True`, `released=True`, `12/12 PASS` |
| `formal2` rank 1 | `exp-1119-202457-299938` | `gpu-h800-0036.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-19T12:29:40Z` – `15:58:37Z` | 1,678 sources `unchanged=True`, `matrix_unchanged=True`, `released=True`, `12/12 PASS` |
| `formal2` rank 2 | `exp-1119-202537-232480` | `gpu-h800-0133.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-19T12:25:47Z` – `15:54:28Z` | 1,678 sources `unchanged=True`, `matrix_unchanged=True`, `released=True`, `12/12 PASS` |
| `formal2` rank 3 | `exp-1119-202617-531871` | `gpu-h800-0180.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-19T12:26:31Z` – `15:51:14Z` | 1,678 sources `unchanged=True`, `matrix_unchanged=True`, `released=True`, `12/12 PASS` |
| Pre-fix `20261119formalq6` | `exp-1120-000001-326951` | `cpu-0119.host.platform.basemind.com` | 0 GPU, 4 CPU, 64 GB | `Succeeded`, owner `0` | `2026-11-19T16:00:05Z` – `16:25:28Z` | `unchanged=True`, `released=True`, `q6_passed=False` (pre-fix reference) |
| Native attr `20261120nativeq6` | `exp-1120-005104-442357` | `cpu-0125.host.platform.basemind.com` | 0 GPU, 4 CPU, 64 GB | `Succeeded`, owner `0` | `2026-11-19T16:51:10Z` – `16:57:08Z` | `unchanged=True`, `released=True`, `native_compute_qualified=True` |
| Failed `20261120formalq6` | `exp-1120-005752-290762` | `cpu-0121.host.platform.shaipower.com` | 0 GPU, 4 CPU, 64 GB | `Failed`, owner `1` | `2026-11-19T16:58:01Z` – `16:58:01Z` | `unchanged=True`, `released=True`; RCA: unresolved relative `--fake-residual-policy` key failed `verify_sources` (`FileNotFoundError`), fixed in `26fc267` |
| Formal Q6 `20261120formalq6_v2` | `exp-1120-010353-430436` | `cpu-0125.host.platform.basemind.com` | 0 GPU, 4 CPU, 64 GB | `Succeeded`, owner `0` | `2026-11-19T17:03:55Z` – `17:32:13Z` | `unchanged=True`, `released=True`, `q6_complete=True`, `q6_passed=True` |

In `20261119formal2`, all 48 commands recorded `15` steps, `60` pipeline receives, `15` strict reductions, and exact per-rank trace counts (`ranks 0/1`: `coarse=140, pp=80, raw=220` in `on`/`on_nvtx`; `ranks 2/3`: `coarse=180, pp=80, raw=260` in `on`/`on_nvtx`; `0/0/0` in `off`/`nvtx`; `.nsys-rep` profile sizes `18.90–19.92 MB`).

## Phase mapping and launch-provenance residual policies

Accepted CMD-to-phase mapping (`target_dense_q6_analysis_20261120formalq6_v2.json`):

- `forward`: `{"forward_step", "get_batch", "loss_func"}`
- `backward`: `{"backward_step", "dp_allreduce", "ep_allreduce", "finalize_model_grads", "tp_allreduce"}`
- `optimizer`: `{"optimizer_step"}`
- `compute_total_scope`: Existing CMD-owned compute GPU-active union over the complete step, formed independently of phases; residual activities remain a separate audited quantity and never enter any phase or compute total.

### Native residual policy (`native_dw`, 120/120 samples qualified, 0 post-policy unexplained)

- Per-sample residual totals: ranks `0/1` = `16` activities (`5` kernels + `11` memcpy, active union median `0.026719 ms` on rank 0, `0.026847 ms` on rank 1); ranks `2/3` = `19` activities (`8` kernels + `11` memcpy, active union median `0.031920 ms` on rank 2, `0.032097 ms` on rank 3); overall `native_dw` residual active median `0.029248 ms` (`0.025728..0.033600 ms`), `0` orphan correlations across all 3 repetitions.

| Native Residual Group | Ranks | Source | Expected Count / Sample | Actual Counts Observed | Kernel Med (ms) | Memcpy Med (ms) | Active Med (ms) | Active Min..Max (ms) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `token_initialization` | 0..3 | `schedules.py:2357` | `kernel: 1` | `[1]` (120/120) | 0.001056 | 0.000000 | 0.001056 | 0.000992..0.001824 |
| `token_accumulation` | 0..3 | `schedules.py:2397,2444` | `kernel: 4` | `[4]` (120/120) | 0.005376 | 0.000000 | 0.005376 | 0.005152..0.006048 |
| `loss_reporting` | 0..3 | `training.py:3601,3603` | r0/1: `0`, r2/3: `kernel: 3` | `[0]` r0/1, `[3]` r2/3 | 0.002912 | 0.000000 | 0.002912 | 0.000000..0.006592 |
| `rerun_decision` | 0..3 | `rerun_state_machine.py:268,270` | `memcpy: 2` | `[2]` (120/120) | 0.000000 | 0.003136 | 0.003136 | 0.002976..0.003520 |
| `samples_seen` | 0..3 | `training.py:3287,3294` | `memcpy: 2` | `[2]` (120/120) | 0.000000 | 0.003265 | 0.003265 | 0.002976..0.004000 |
| `observer_norm` | 0..3 | `core020_capture.py` optimizer wrapper | `memcpy: 1` | `[1]` (120/120) | 0.000000 | 0.002432 | 0.002432 | 0.002399..0.002720 |
| `update_success` | 0..3 | `common_utils.py:402,404` | `memcpy: 2` | `[2]` (120/120) | 0.000000 | 0.003040 | 0.003040 | 0.002975..0.004000 |
| `norm_statistic` | 0..3 | `common_utils.py:379,381,385` | `memcpy: 4` | `[4]` (120/120) | 0.000000 | 0.007744 | 0.007744 | 0.007487..0.008768 |

### Fake residual policy (`fake_nvtx` & `fake_on_nvtx`, 240/240 samples qualified, 0 post-policy unexplained)

Source-bound via `target_dense_fake_residual_policy_20261120.json` (9 provenance groups ordered by position and enclosing ATen/NVTX launch range; never inherited from native):

- `fake_nvtx`: `120/120` qualified, `0` unexplained, `0` orphans; residual active median `0.030544 ms` (`0.026881..0.034304 ms`: rank 0 `0.027616`, rank 1 `0.027200`, rank 2 `0.033038`, rank 3 `0.033038`).
- `fake_on_nvtx`: `120/120` qualified, `0` unexplained, `0` orphans; residual active median `0.030207 ms` (`0.026687..0.033695 ms`: rank 0 `0.027665`, rank 1 `0.027040`, rank 2 `0.032704`, rank 3 `0.033041`).

Values below are from `fake_on_nvtx` (the Q6 compute comparison source; `fake_nvtx` differs by `<= 0.000160 ms`):

| Fake Residual Group | Position | Required Enclosing NVTX | Source | Expected Count (r0/1 \| r2/3) | Actual Counts (`fake_on_nvtx`) | Active Med (ms) | Active Min..Max (ms) |
| --- | --- | --- | --- | --- | --- | ---: | --- |
| `fake_token_initialization` | `before_forward` | `aten::zeros`, `aten::zero_`, `aten::fill_` | `schedules.py:2357` | `k:1 \| k:1` | `[1]` | 0.000992 | 0.000960..0.001280 |
| `fake_token_accumulation` | `before_optimizer` | `aten::add_` | `schedules.py:2397,2444` | `k:4 \| k:4` | `[4]` | 0.005664 | 0.005503..0.006240 |
| `fake_pre_optimizer_scalar_construct` | `before_optimizer` | `aten::to`, `aten::_to_copy`, `aten::copy_` | `rerun_state_machine.py:268`; `training.py:3287` | `m:2 \| m:2` | `[2]` | 0.001632 | 0.001440..0.001696 |
| `fake_pre_optimizer_scalar_read` | `before_optimizer` | `aten::item`, `aten::_local_scalar_dense` | `rerun_state_machine.py:270`; `training.py:3294` | `m:2 \| m:2` | `[2]` | 0.005504 | 0.005312..0.006304 |
| `fake_post_optimizer_scalar_construct` | `after_optimizer` | `aten::to`, `aten::_to_copy`, `aten::copy_` | `common_utils.py:381,402` | `m:2 \| m:2` | `[2]` | 0.001632 | 0.001600..0.001696 |
| `fake_post_optimizer_scalar_read` | `after_optimizer` | `aten::item`, `aten::_local_scalar_dense` | `core020_capture.py:345`; `common_utils.py:379,385,404` | `m:5 \| m:5` | `[5]` | 0.011456 | 0.011232..0.012032 |
| `fake_loss_reporting_cat` | `after_optimizer` | `aten::cat` | `training.py:3601` | `k:0 \| k:1` | `[0]` r0/1, `[1]` r2/3 | 0.000799 | 0.000000..0.001888 |
| `fake_loss_reporting_sum` | `after_optimizer` | `aten::sum` | `training.py:3601` | `k:0 \| k:1` | `[0]` r0/1, `[1]` r2/3 | 0.001472 | 0.000000..0.003679 |
| `fake_loss_reporting_div` | `after_optimizer` | `aten::div` | `training.py:3603` | `k:0 \| k:1` | `[0]` r0/1, `[1]` r2/3 | 0.000576 | 0.000000..0.001408 |

*(Abbreviations: `k` = kernel, `m` = memcpy; residuals are `~0.008%` of the `367.85 ms` step and stay outside compute and phase totals.)*

## Compute GPU-active accuracy (`fake_on_nvtx` vs `native_dw`)

### All 48 per-repetition, per-rank, per-phase compute verdicts (`<= 5.00%`)

| Rep | Rank | Phase | Native Actual (ms) | Actual Min..Max (ms) | Fake Predicted (ms) | Pred Min..Max (ms) | Abs Error (ms) | Rel Error (%) | Limit | Verdict |
| ---: | ---: | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| 0 | 0 | `total` | 152.000035 | 151.907..152.060 | 152.548016 | 152.377..152.577 | 0.547981 | 0.360514% | 5.00% | `PASS` |
| 0 | 0 | `forward` | 15.960645 | 15.935..15.977 | 15.976087 | 15.950..15.999 | 0.015442 | 0.096747% | 5.00% | `PASS` |
| 0 | 0 | `backward` | 53.551428 | 53.492..53.597 | 54.070591 | 54.040..54.122 | 0.519163 | 0.969467% | 5.00% | `PASS` |
| 0 | 0 | `optimizer` | 82.484484 | 82.462..82.512 | 82.486651 | 82.387..82.541 | 0.002167 | 0.002628% | 5.00% | `PASS` |
| 0 | 1 | `total` | 152.044858 | 151.990..152.094 | 151.926340 | 151.755..152.032 | 0.118517 | 0.077949% | 5.00% | `PASS` |
| 0 | 1 | `forward` | 15.973537 | 15.931..16.000 | 15.842244 | 15.804..15.881 | 0.131293 | 0.821941% | 5.00% | `PASS` |
| 0 | 1 | `backward` | 53.556393 | 53.514..53.592 | 53.553265 | 53.468..53.604 | 0.003127 | 0.005839% | 5.00% | `PASS` |
| 0 | 1 | `optimizer` | 82.509513 | 82.451..82.581 | 82.547721 | 82.442..82.568 | 0.038207 | 0.046307% | 5.00% | `PASS` |
| 0 | 2 | `total` | 153.565124 | 153.433..153.679 | 153.466438 | 153.365..153.555 | 0.098686 | 0.064263% | 5.00% | `PASS` |
| 0 | 2 | `forward` | 17.602672 | 17.529..17.617 | 17.338721 | 17.303..17.366 | 0.263951 | 1.499494% | 5.00% | `PASS` |
| 0 | 2 | `backward` | 53.986951 | 53.907..54.044 | 53.882657 | 53.817..53.954 | 0.104294 | 0.193183% | 5.00% | `PASS` |
| 0 | 2 | `optimizer` | 81.986322 | 81.952..82.042 | 82.251492 | 82.212..82.285 | 0.265170 | 0.323432% | 5.00% | `PASS` |
| 0 | 3 | `total` | 154.074304 | 153.859..154.135 | 153.559021 | 153.511..153.664 | 0.515283 | 0.334438% | 5.00% | `PASS` |
| 0 | 3 | `forward` | 17.568959 | 17.522..17.598 | 17.431351 | 17.367..17.448 | 0.137609 | 0.783251% | 5.00% | `PASS` |
| 0 | 3 | `backward` | 54.546407 | 54.466..54.569 | 53.912217 | 53.883..53.979 | 0.634189 | 1.162660% | 5.00% | `PASS` |
| 0 | 3 | `optimizer` | 81.957126 | 81.871..82.002 | 82.233804 | 82.139..82.298 | 0.276678 | 0.337589% | 5.00% | `PASS` |
| 1 | 0 | `total` | 151.978977 | 151.871..152.119 | 152.524931 | 152.419..152.577 | 0.545954 | 0.359230% | 5.00% | `PASS` |
| 1 | 0 | `forward` | 15.968910 | 15.925..15.994 | 15.976477 | 15.925..15.998 | 0.007567 | 0.047389% | 5.00% | `PASS` |
| 1 | 0 | `backward` | 53.560668 | 53.503..53.602 | 54.069997 | 53.967..54.103 | 0.509329 | 0.950938% | 5.00% | `PASS` |
| 1 | 0 | `optimizer` | 82.474301 | 82.432..82.529 | 82.480928 | 82.455..82.526 | 0.006626 | 0.008034% | 5.00% | `PASS` |
| 1 | 1 | `total` | 152.071772 | 151.956..152.126 | 151.892226 | 151.762..151.925 | 0.179546 | 0.118067% | 5.00% | `PASS` |
| 1 | 1 | `forward` | 15.976273 | 15.968..16.001 | 15.855555 | 15.812..15.873 | 0.120718 | 0.755608% | 5.00% | `PASS` |
| 1 | 1 | `backward` | 53.584675 | 53.548..53.623 | 53.532804 | 53.443..53.565 | 0.051870 | 0.096800% | 5.00% | `PASS` |
| 1 | 1 | `optimizer` | 82.514772 | 82.421..82.534 | 82.510555 | 82.458..82.554 | 0.004217 | 0.005111% | 5.00% | `PASS` |
| 1 | 2 | `total` | 153.536002 | 153.248..153.613 | 153.507306 | 153.415..153.592 | 0.028696 | 0.018690% | 5.00% | `PASS` |
| 1 | 2 | `forward` | 17.583525 | 17.519..17.592 | 17.349441 | 17.320..17.376 | 0.234084 | 1.331269% | 5.00% | `PASS` |
| 1 | 2 | `backward` | 53.949513 | 53.852..53.999 | 53.906418 | 53.867..53.958 | 0.043096 | 0.079882% | 5.00% | `PASS` |
| 1 | 2 | `optimizer` | 81.994072 | 81.846..82.038 | 82.248294 | 82.183..82.336 | 0.254222 | 0.310049% | 5.00% | `PASS` |
| 1 | 3 | `total` | 154.095437 | 153.852..154.180 | 153.567867 | 153.511..153.618 | 0.527570 | 0.342366% | 5.00% | `PASS` |
| 1 | 3 | `forward` | 17.565231 | 17.502..17.581 | 17.435077 | 17.405..17.460 | 0.130154 | 0.740978% | 5.00% | `PASS` |
| 1 | 3 | `backward` | 54.534199 | 54.437..54.576 | 53.935316 | 53.873..53.961 | 0.598883 | 1.098179% | 5.00% | `PASS` |
| 1 | 3 | `optimizer` | 81.977321 | 81.913..82.032 | 82.196577 | 82.165..82.247 | 0.219256 | 0.267459% | 5.00% | `PASS` |
| 2 | 0 | `total` | 152.015208 | 151.858..152.143 | 152.526420 | 152.398..152.616 | 0.511212 | 0.336290% | 5.00% | `PASS` |
| 2 | 0 | `forward` | 15.964451 | 15.937..15.986 | 15.954411 | 15.926..15.969 | 0.010039 | 0.062883% | 5.00% | `PASS` |
| 2 | 0 | `backward` | 53.580783 | 53.512..53.628 | 54.086979 | 53.994..54.119 | 0.506196 | 0.944734% | 5.00% | `PASS` |
| 2 | 0 | `optimizer` | 82.484981 | 82.371..82.543 | 82.485378 | 82.447..82.569 | 0.000397 | 0.000482% | 5.00% | `PASS` |
| 2 | 1 | `total` | 152.057211 | 151.980..152.146 | 151.957085 | 151.797..151.996 | 0.100126 | 0.065848% | 5.00% | `PASS` |
| 2 | 1 | `forward` | 15.978728 | 15.949..15.999 | 15.843836 | 15.801..15.858 | 0.134892 | 0.844197% | 5.00% | `PASS` |
| 2 | 1 | `backward` | 53.589502 | 53.546..53.617 | 53.570943 | 53.464..53.603 | 0.018559 | 0.034632% | 5.00% | `PASS` |
| 2 | 1 | `optimizer` | 82.497892 | 82.391..82.569 | 82.533681 | 82.492..82.584 | 0.035789 | 0.043382% | 5.00% | `PASS` |
| 2 | 2 | `total` | 153.561678 | 153.337..153.628 | 153.497388 | 153.338..153.568 | 0.064290 | 0.041866% | 5.00% | `PASS` |
| 2 | 2 | `forward` | 17.582827 | 17.517..17.608 | 17.343686 | 17.284..17.366 | 0.239141 | 1.360083% | 5.00% | `PASS` |
| 2 | 2 | `backward` | 53.962271 | 53.856..54.022 | 53.900914 | 53.806..53.934 | 0.061357 | 0.113704% | 5.00% | `PASS` |
| 2 | 2 | `optimizer` | 82.006735 | 81.964..82.037 | 82.255803 | 82.195..82.332 | 0.249069 | 0.303717% | 5.00% | `PASS` |
| 2 | 3 | `total` | 154.056073 | 153.799..154.138 | 153.537166 | 153.442..153.628 | 0.518908 | 0.336831% | 5.00% | `PASS` |
| 2 | 3 | `forward` | 17.560782 | 17.512..17.585 | 17.362576 | 17.334..17.406 | 0.198206 | 1.128685% | 5.00% | `PASS` |
| 2 | 3 | `backward` | 54.512218 | 54.422..54.555 | 53.956463 | 53.908..54.000 | 0.555756 | 1.019506% | 5.00% | `PASS` |
| 2 | 3 | `optimizer` | 81.981581 | 81.865..82.039 | 82.208467 | 82.145..82.244 | 0.226886 | 0.276753% | 5.00% | `PASS` |

### Three-repetition descriptive compute medians and spreads (`descriptive_only=True`)

| Rank | Phase | Native 3-Rep Median (ms) | Native Min..Max (Range ms) | Fake 3-Rep Median (ms) | Fake Min..Max (Range ms) | Abs Error (ms) | Rel Error (%) | Verdict |
| ---: | --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| 0 | `backward` | 53.560668 | 53.551..53.581 (0.029) | 54.070591 | 54.070..54.087 (0.017) | 0.509923 | 0.952048% | `PASS` |
| 0 | `forward` | 15.964451 | 15.961..15.969 (0.008) | 15.976087 | 15.954..15.976 (0.022) | 0.011636 | 0.072887% | `PASS` |
| 0 | `optimizer` | 82.484484 | 82.474..82.485 (0.011) | 82.485378 | 82.481..82.487 (0.006) | 0.000894 | 0.001084% | `PASS` |
| 0 | `total` | 152.000035 | 151.979..152.015 (0.036) | 152.526420 | 152.525..152.548 (0.023) | 0.526384 | 0.346306% | `PASS` |
| 1 | `backward` | 53.584675 | 53.556..53.590 (0.033) | 53.553265 | 53.533..53.571 (0.038) | 0.031409 | 0.058616% | `PASS` |
| 1 | `forward` | 15.976273 | 15.974..15.979 (0.005) | 15.843836 | 15.842..15.856 (0.013) | 0.132436 | 0.828954% | `PASS` |
| 1 | `optimizer` | 82.509513 | 82.498..82.515 (0.017) | 82.533681 | 82.511..82.548 (0.037) | 0.024168 | 0.029291% | `PASS` |
| 1 | `total` | 152.057211 | 152.045..152.072 (0.027) | 151.926340 | 151.892..151.957 (0.065) | 0.130871 | 0.086067% | `PASS` |
| 2 | `backward` | 53.962271 | 53.950..53.987 (0.037) | 53.900914 | 53.883..53.906 (0.024) | 0.061357 | 0.113704% | `PASS` |
| 2 | `forward` | 17.583525 | 17.583..17.603 (0.020) | 17.343686 | 17.339..17.349 (0.011) | 0.239839 | 1.363996% | `PASS` |
| 2 | `optimizer` | 81.994072 | 81.986..82.007 (0.020) | 82.251492 | 82.248..82.256 (0.008) | 0.257420 | 0.313950% | `PASS` |
| 2 | `total` | 153.561678 | 153.536..153.565 (0.029) | 153.497388 | 153.466..153.507 (0.041) | 0.064290 | 0.041866% | `PASS` |
| 3 | `backward` | 54.534199 | 54.512..54.546 (0.034) | 53.935316 | 53.912..53.956 (0.044) | 0.598883 | 1.098179% | `PASS` |
| 3 | `forward` | 17.565231 | 17.561..17.569 (0.008) | 17.431351 | 17.363..17.435 (0.073) | 0.133881 | 0.762190% | `PASS` |
| 3 | `optimizer` | 81.977321 | 81.957..81.982 (0.024) | 82.208467 | 82.197..82.234 (0.037) | 0.231146 | 0.281963% | `PASS` |
| 3 | `total` | 154.074304 | 154.056..154.095 (0.039) | 153.559021 | 153.537..153.568 (0.031) | 0.515283 | 0.334438% | `PASS` |

*(Across repetitions 0–2 on native compute `total`, every rank varies by at most `0.039 ms`, compared with up to `8.84 ms` prior to moving the coalesced DP all-reduce collective out of backward compute.)*

## Two-way backward breakdown (accepted compute vs `dp`/`tp`/`ep` collective breakout)

Per the 2026-11-19 23:10 HKT decision, backward accuracy is reported two ways: (1) under the formal launch-provenance attribution after fixing `_coalescing_manager` in `analyze_nsys_launches.py` (`fdaea6f`, `20261120formalq6_v2`), and (2) against the pre-fix `20261119formalq6` run where coalesced `dp_allreduce` collectives leaked into `dp_allreduce|phase=compute`, alongside an explicit collective breakout:

- **Collective kernel breakout (`native_dw` and `20261119dx` across 120 measured samples):**
  - `dp_allreduce`: `ncclDevKernel_AllReduce_Sum_f16_RING_LL`, `count=1` per rank-step, moved verbatim from native `backward` compute into native `communication` (`min=41.664854 ms`, `median=42.950226 ms`, `max=59.524912 ms`; sample-by-sample `|(before_bw - v2_bw) - (v2_comm - before_comm)| == 0.000000000 ms` across all 120 samples). Per `20261119dx`, this single kernel carried `+2.389` to `+17.789 ms` delta over the repetition-rank fastest sample (largest contributor in 98/120 samples, median `99.4%` of delta, `delta_overlap_comm_ms == 0.0 ms` everywhere) due to DP rank arrival skew (`param_and_grad_buffer.py:769` `_coalescing_manager.__exit__()`). Native `communication` active union medians increased from `81.608–98.200 ms` (`before`) to `124.501–144.134 ms` (`v2`).
  - `tp_allreduce`: `0` (`TP=1`; absent from `formal2` `coarse_per_measured_step` and absent from `20261119dx` backward NCCL kernels).
  - `ep_allreduce`: `0` in `formal2` `coarse_per_measured_step` across all 4 ranks and absent from `20261119dx` backward NCCL kernels. Any non-coalesced `finalize_model_grads` reduction in native capture remained inside native `communication` in both `before` and `v2`.

| Rep | Rank | Formal `v2` Native BW (ms) | Fake BW (ms) | Formal BW Rel Err | Native `v2` Comm Union (ms) | Coalesced DP AllReduce (`before - v2`, ms) | Pre-Fix `formalq6` Native BW (ms) | Pre-Fix BW Rel Err | Pre-Fix Total Rel Err |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 53.551428 | 54.070591 | 0.969467% (`PASS`) | 136.254210 | 42.357765 | 95.913713 | 43.625797% | 21.511760% |
| 0 | 1 | 53.556393 | 53.553265 | 0.005839% (`PASS`) | 133.322210 | 41.739684 | 95.310254 | 43.811643% | 21.599581% |
| 0 | 2 | 53.986951 | 53.882657 | 0.193183% (`PASS`) | 125.358628 | 42.742384 | 96.747053 | 44.305635% | 21.833532% |
| 0 | 3 | 54.546407 | 53.912217 | 1.162660% (`PASS`) | 126.882600 | 43.023866 | 97.589267 | 44.755997% | 22.105959% |
| 1 | 0 | 53.560668 | 54.069997 | 0.950938% (`PASS`) | 144.133783 | 49.075107 | 102.618618 | 47.309760% | 24.127897% |
| 1 | 1 | 53.584675 | 53.532804 | 0.096800% (`PASS`) | 140.626316 | 41.764214 | 95.360228 | 43.862545% | 21.648497% |
| 1 | 2 | 53.949513 | 53.906418 | 0.079882% (`PASS`) | 135.592421 | 49.085808 | 103.023400 | 47.675560% | 24.239858% |
| 1 | 3 | 54.534199 | 53.935316 | 1.098179% (`PASS`) | 124.501242 | 43.270588 | 97.805962 | 44.854776% | 22.155396% |
| 2 | 0 | 53.580783 | 54.086979 | 0.944734% (`PASS`) | 129.644220 | 41.949353 | 95.534028 | 43.384592% | 21.369491% |
| 2 | 1 | 53.589502 | 53.570943 | 0.034632% (`PASS`) | 133.363094 | 43.802641 | 97.405887 | 45.002355% | 22.424927% |
| 2 | 2 | 53.962271 | 53.900914 | 0.113704% (`PASS`) | 125.314341 | 42.759252 | 96.714782 | 44.268174% | 21.795415% |
| 2 | 3 | 54.512218 | 53.956463 | 1.019506% (`PASS`) | 126.212665 | 44.438177 | 98.893481 | 45.439818% | 22.639390% |

*(Cross-check against `20261120nativeq6`: every repetition × rank compute total and phase median in `native_dw` matches `target_dense_q6_analysis_20261120nativeq6.json` to `0.000000000 ms`.)*

## Explanatory compute controls (`diagnostic_only=True`)

| Comparison | Phase | Cells <= 5% | Actual (`min..max` ms) | Predicted (`min..max` ms) | Rel Error (`min..max`, med) |
| --- | --- | ---: | --- | --- | --- |
| `CMD toggle: on_nvtx vs nvtx` | `total` | 12/12 | 151.897..153.598 | 151.892..153.568 | 0.001159%..0.081338% (med 0.021925%) |
| `CMD toggle: on_nvtx vs nvtx` | `forward` | 12/12 | 15.841..17.426 | 15.842..17.435 | 0.010438%..0.874767% (med 0.071335%) |
| `CMD toggle: on_nvtx vs nvtx` | `backward` | 12/12 | 53.516..54.082 | 53.533..54.087 | 0.000774%..0.101794% (med 0.019427%) |
| `CMD toggle: on_nvtx vs nvtx` | `optimizer` | 12/12 | 82.196..82.526 | 82.197..82.548 | 0.009214%..0.045918% (med 0.016379%) |
| `Unprofiled CMD event vs on_nvtx active` | `total` | 0/12 | 151.892..153.568 | 277.950..298.905 | 82.204926%..94.640328% (med 85.045064%) |
| `Unprofiled CMD event vs on_nvtx active` | `forward` | 0/12 | 15.842..17.435 | 108.990..125.330 | 551.584626%..618.838257% (med 583.546841%) |
| `Unprofiled CMD event vs on_nvtx active` | `backward` | 0/12 | 53.533..54.087 | 82.510..87.390 | 53.045087%..63.033942% (med 59.189340%) |
| `Unprofiled CMD event vs on_nvtx active` | `optimizer` | 12/12 | 82.197..82.548 | 84.240..84.835 | 2.460584%..2.770857% (med 2.558902%) |

`CMD toggle: on_nvtx vs nvtx` agrees within `<= 0.875%` across all 48 cells, confirming that `CMD` event recording does not distort GPU-active compute duration. Conversely, unprofiled `CMD` CUDA-event wall intervals (`on`) overestimate GPU-active kernel time on `forward` (`~109–125 ms` vs `~15.8–17.4 ms`) and `backward` (`~82.5–87.4 ms` vs `~53.5–54.1 ms`) because `event_on` CMD durations include host dispatch gaps and inter-microbatch CPU/pipeline synchronization while simulator step replay uses the full `on` trace timeline.

## Step simulation results (`<= 10.00%`)

| Mode | Rep | Role | Native Trace-Off Actual (ms) | Actual Min..Max (ms) | Predicted Step (ms) | Pred Min..Max (ms) | Abs Error (ms) | Rel Error (%) | Samples >10% | Verdict |
| --- | ---: | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| `event_on` | 0 | Formal | 369.200800 | 362.812..407.075 | 390.340000 | 385.890..404.720 | 21.139200 | 5.725665% | 0/10 | `PASS` |
| `event_on` | 1 | Formal | 361.770470 | 360.039..365.016 | 395.645000 | 381.420..402.440 | 33.874530 | 9.363542% | 1/10 | `PASS` |
| `event_on` | 2 | Formal | 367.852308 | 362.369..397.734 | 385.500000 | 375.620..419.140 | 17.647692 | 4.797494% | 1/10 | `PASS` |
| `event_on_nvtx` | 0 | Diagnostic (Nsight) | 369.200800 | 362.812..407.075 | 580.190000 | 563.430..1193.710 | 210.989200 | 57.147547% | 10/10 | `FAIL` |
| `event_on_nvtx` | 1 | Diagnostic (Nsight) | 361.770470 | 360.039..365.016 | 582.965000 | 575.000..1232.610 | 221.194530 | 61.142229% | 10/10 | `FAIL` |
| `event_on_nvtx` | 2 | Diagnostic (Nsight) | 367.852308 | 362.369..397.734 | 576.480000 | 559.210..1570.690 | 208.627692 | 56.715070% | 10/10 | `FAIL` |

In diagnostic `event_on_nvtx`, untrimmed sample `11` exhibits Nsight profiler stall spikes of `1193.71 ms` (`rep=0`), `1232.61 ms` (`rep=1`), and `1570.69 ms` (`rep=2`), confirming why Nsight modes (`nvtx`, `on_nvtx`) are restricted to compute attribution and never used as formal step timing inputs.

All 30 formal `event_on` measured step comparisons (untrimmed):

| Rep | Step | Native Actual (ms) | `event_on` Predicted (ms) | Abs Error (ms) | Rel Error (%) | Verdict |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 5 | 407.075282 | 390.43 | 16.645282 | 4.088994% | `PASS` |
| 0 | 6 | 364.379026 | 387.92 | 23.540974 | 6.460573% | `PASS` |
| 0 | 7 | 362.811670 | 387.47 | 24.658330 | 6.796455% | `PASS` |
| 0 | 8 | 363.156814 | 390.25 | 27.093186 | 7.460465% | `PASS` |
| 0 | 9 | 365.737338 | 390.74 | 25.002662 | 6.836235% | `PASS` |
| 0 | 10 | 366.982650 | 394.48 | 27.497350 | 7.492820% | `PASS` |
| 0 | 11 | 372.350376 | 399.75 | 27.399624 | 7.358559% | `PASS` |
| 0 | 12 | 372.930408 | 404.72 | 31.789592 | 8.524269% | `PASS` |
| 0 | 13 | 371.418949 | 386.80 | 15.381051 | 4.141159% | `PASS` |
| 0 | 14 | 386.389077 | 385.89 | 0.499077 | 0.129164% | `PASS` |
| 1 | 5 | 360.039283 | 402.44 | 42.400717 | 11.776692% | `FAIL` |
| 1 | 6 | 360.958416 | 387.70 | 26.741584 | 7.408494% | `PASS` |
| 1 | 7 | 361.168981 | 396.75 | 35.581019 | 9.851627% | `PASS` |
| 1 | 8 | 364.335030 | 398.50 | 34.164970 | 9.377350% | `PASS` |
| 1 | 9 | 362.825785 | 396.02 | 33.194215 | 9.148803% | `PASS` |
| 1 | 10 | 361.702707 | 395.27 | 33.567293 | 9.280354% | `PASS` |
| 1 | 11 | 361.370787 | 391.31 | 29.939213 | 8.284901% | `PASS` |
| 1 | 12 | 361.838233 | 396.41 | 34.571767 | 9.554482% | `PASS` |
| 1 | 13 | 364.120830 | 381.42 | 17.299170 | 4.750942% | `PASS` |
| 1 | 14 | 365.015537 | 389.59 | 24.574463 | 6.732443% | `PASS` |
| 2 | 5 | 362.369206 | 390.45 | 28.080794 | 7.749222% | `PASS` |
| 2 | 6 | 367.928859 | 387.56 | 19.631141 | 5.335581% | `PASS` |
| 2 | 7 | 367.411342 | 419.14 | 51.728658 | 14.079222% | `FAIL` |
| 2 | 8 | 369.714364 | 383.44 | 13.725636 | 3.712497% | `PASS` |
| 2 | 9 | 366.636962 | 381.29 | 14.653038 | 3.996607% | `PASS` |
| 2 | 10 | 366.779592 | 392.50 | 25.720408 | 7.012497% | `PASS` |
| 2 | 11 | 367.775757 | 380.44 | 12.664243 | 3.443469% | `PASS` |
| 2 | 12 | 368.245285 | 375.62 | 7.374715 | 2.002664% | `PASS` |
| 2 | 13 | 397.733841 | 396.09 | 1.643841 | 0.413302% | `PASS` |
| 2 | 14 | 392.097864 | 379.35 | 12.747864 | 3.251195% | `PASS` |

### Diagnostic `active_on_nvtx` (`120/120 NOT_RUN`)

- **Observed:** All `120` diagnostic `active_on_nvtx` conversion attempts in `20261120formalq6_v2` recorded `"active_on_nvtx rep<R> rank<N> sample<S> NOT_RUN: Compute commands are absent from the complete profiler trace"` (`limitations` count `120`), so no `active_on_nvtx` step simulation ran.
- **Inferred root cause (from source inspection):** In [core020_capture.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py#L118-L123) and [core020_capture.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/megatron/profiler/core020_capture.py#L359-L363), `CoarseCapture.observed(...)` wraps `model.zero_grad_buffer` and `optimizer.zero_grad` with standalone `self.command("optimizer_step")` instances that emit NVTX `phase=compute` ranges with their own `cmd_uid`s without emitting trace lines into `rank<N>.txt`. In [build_active_compute_trace.py](file:///data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/tests/integration/megatron_fidelity/build_active_compute_trace.py#L42-L52), `by_uid.keys() - set(trace_uids)` rejects any step whose profiled compute `cmd_uid` set is not a subset of the `rank<N>.txt` line `cmd_uid`s (`ValueError("Compute commands are absent from the complete profiler trace")`). Note: individual cloud `on_nvtx` `*.launches.json` activity entries were not opened directly to inspect those standalone `cmd_uid` records; `active_on_nvtx` is strictly diagnostic and does not affect formal `event_on` or `compute` Q6 acceptance.

## Observations vs inferences and verification limits

- **Directly observed:** All receipt statuses, node assignments, `48/48` `formal2` command outcomes, `360/360` attribution qualifications (`0` post-policy unexplained), `48/48` compute verdicts, `16/16` descriptive summaries, `96` explanatory compute rows, `3/3` `event_on` repetition PASS verdicts (`30` per-sample simulations), `3/3` `event_on_nvtx` diagnostic FAIL verdicts, `120` `active_on_nvtx` `NOT_RUN` messages, and the `0.000000000 ms` identity between `20261119formalq6` -> `20261120formalq6_v2` backward delta and communication delta were read directly from retained task receipts and analysis JSONs.
- **Inferences:** Attributing the `active_on_nvtx` `NOT_RUN` refusal specifically to `CoarseCapture.observed(...)` on `zero_grad_buffer` / `optimizer.zero_grad` is inferred from source code and the exact raised `ValueError` string rather than direct inspection of a cloud `projection`/`.launches.json` file.
- **Limits:**
  1. This report settles **Dense GPT Stage B** (`TP=1, PP=2, DP=2`, `--overlap-grad-reduce` off, `local` transformer impl, `fp16`); it does not establish Qwen3 MoE accuracy, `--overlap-grad-reduce` overlap fidelity, or full-size Stage A accuracy.
  2. Native step timing reference (`ac`) runs all 4 ranks on one 8-H800 node, whereas `formal2` captures 1 rank per node across 4 separate H800 nodes replaying native `off` PP/DP operands; fake-side network/synchronization waits reflect replayed operand captures plus analytical simulator interconnect tables rather than multi-node distributed execution.
  3. Residual policies exclude tiny bookkeeping (`~0.03 ms` out of `367.85 ms`) from phases and totals under source-bound per-sample count checks; compute and step tolerances (`5%` and `10%`) remain unchanged and untrimmed.
