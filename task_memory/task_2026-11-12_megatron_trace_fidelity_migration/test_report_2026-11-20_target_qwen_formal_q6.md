# Target Qwen3 MoE Formal Q6 Report (core_v0.20.0)

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-20 | Published completed Qwen3 MoE dual-case formal Q6 verification report (`20261120qwenformalq6_expert_v3` and `20261120qwenformalq6_tp_v3` under `20261120qwenformal3` + Decision A1): `1,440/1,440` attribution rank-samples qualified (`0` unexplained, `0` orphans), strict `active_ms` primary verdicts alongside `gpu_activity_ms`/`4`-stream `nvjet_sm90` peer-wait overlap `ov`, two-way backward breakout (`reduce_scatter` + `dp`/`tp`/`ep`), `event_on` step verdicts with host-CPU-dispatch root-cause evidence, and full RJob audit including archived stopped `tp_r3`. |

## Summary verdict

Formal Q6 evaluation of Qwen3 MoE across both required 8-GPU topologies under NVIDIA Megatron-LM `core_v0.20.0` (`685fb8b`, `12` layers, `hidden=1024`, `16` attention heads, `32` experts, top-k=`4`, BF16, `TEGroupedMLP`, `micro_batch_size=1`, `seq_length=256`, `8` microbatches) is **complete (`q6_complete=True`) and source-verified**, with strict primary `active_ms` (`<= 5.00%`) and `event_on` step (`<= 10.00%`) gates reported verbatim under Decision `A1` (`trimming=False`, `scaling=False`, `5` warmup + `10` measured × `3` repetitions):

- **Attribution & residual qualification (`1,440/1,440` measured rank-samples qualified, `0` unexplained, `0` orphans):** All `720/720` `expert_replicas` rank-samples (`240` `native_reference` + `240` `fake_nvtx` + `240` `fake_on_nvtx`) and `720/720` `tensor_parallel` rank-samples (`240` + `240` + `240`) match the 18 `exact_ranges` provenance groups (`79` Stage-0 / `34` Stage-1 out-of-CMD activities per sample) under independent source-bound `native` and `fake` residual policies (`residual_policy_status={'native': True, 'fake': True}`), with `0` orphan correlations across all 18 captures.
- **Primary compute verdict (`active_ms <= 5.00%`):** Overall **`173/192 PASS`**, `q6_passed=False`, `compute.passed=False` strictly due to multi-rank Stage-0 `4`-stream `nvjet_sm90` peer-wait overlap compressing Native `active_ms` relative to uncoupled `1`-GPU `FakeProcessGroup` (`ov = 0.000 ms` everywhere on Fake):
  - **`expert_replicas` (`TP=1, PP=2, DP=4, EP=2, GBS=32`):** **`88/96 PASS`** (`compute.passed=False`). Stage 1 (`ranks 4..7`) passes **`48/48`** (`max_abs_rel = 3.217%`), and `optimizer` passes **`24/24`** across all ranks (`max_abs_rel = 0.383%`). All `8` FAIL cells sit on Stage 0 (`ranks 1, 2, 3`: `+5.027%` to `+10.154%`), tracking Native `ov` up to `7.931 ms` (difference of medians; `7.778 ms` median of per-sample differences).
  - **`tensor_parallel` (`TP=2, PP=2, DP=2, EP=2, GBS=16`):** **`85/96 PASS`** (`compute.passed=False`). Stage 1 (`ranks 4..7`) passes **`48/48`** (`max_abs_rel = 4.418%`), `forward` passes **`24/24`**, and `optimizer` passes **`24/24`** (`max_abs_rel = 0.401%`). All `11` FAIL cells sit on Stage 0 (`ranks 0, 1, 2, 3` in `backward`/`total`: `+5.045%` to `+9.096%`), matching Native `ov` of `5.420–7.158 ms` while unblocked Stage-0 cells (`ov < 1.0 ms`, e.g., `rep 2 rank 2` `ov=0.548 ms`) match within `0.02%`.
- **CPU simulator admissions (`20/20 PASS`, `0` failures):** `20261120qwenadmission_expert_v3` (`10/10` samples, `simulation_failures=[]`) and `20261120qwenadmission_tp_v3` (`10/10` samples, `simulation_failures=[]`) both `Succeeded` and released.
- **End-to-end step simulation (`event_on` vs native `off <= 10.00%`):** **`2/6 PASS`** (`simulation_failures=[]`):
  - **`expert_replicas` (`2/3 PASS`, `steps.passed=False`):** `rep 0` `665.728` vs `779.950 ms` (`+17.158%`, `FAIL`), `rep 1` `779.612` vs `774.120 ms` (`-0.704%`, `PASS`), `rep 2` `731.541` vs `765.085 ms` (`+4.585%`, `PASS`); 3-rep descriptive median `731.541` vs `774.120 ms` (`+5.820%`, `PASS`). Qwen3 MoE (`64` experts, `mbs=1`) is `~92%` host-dispatch-dominated (`~61 ms` GPU active vs `~730 ms` wall), so Native `off` on `gpu-h800-0096` swung `113.884 ms` across repetitions while `fake on` predictions stayed within `14.865 ms`.
  - **`tensor_parallel` (`0/3 PASS`, `steps.passed=False`):** `rep 0` `841.498` vs `965.215 ms` (`+14.702%`, `FAIL`), `rep 1` `844.251` vs `950.335 ms` (`+12.565%`, `FAIL`), `rep 2` `793.202` vs `944.655 ms` (`+19.094%`, `FAIL`); 3-rep descriptive median `841.498` vs `950.335 ms` (`+12.934%`, `FAIL`). With `TP=2` adding `576` extra collectives/step (`~909–933` sub-ops vs `~364–388` in `expert_replicas`), `fake on` host-side `CMD` wrapper/event instrumentation inflates `event_on` `sum_cmd_duration` (`compute_ms` fed into `simu_engine`) to `731.465–800.180 ms` (~14–15× GPU-active time) before `simu_engine` adds `~175 ms` simulated communication.

## Environment, commands, and execution receipts

- **Repository / commits:** branch `trace-fidelity-target-reductions`, pinned upstream target `/data/ycfeng/tmp/megatron-target-685fb8b` (`core_v0.20.0`, commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`); `formal3` capture/attribution/replay fixes committed at `ee7f180`, worker `$TMPDIR` Nsight fix + pilots committed at `6b876c9`, local-`$TMPDIR` Native Waves 1C/2C (`20261120qwennativedet_local` + `expert_det_v3`/`tp_det_v3`) committed at `4f2f084`, `expert_v3` Q6 + `7/8 TP` + residual policies/unit tests committed at `ba19753`.
- **Execution environment:** Company image `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`; container/analysis Python `3.12.13` (`/data/ycfeng/envs/megatron-core020-cu130/bin/python`); StepMind host launcher `/data/ycfeng/tmp/stepmind-env/bin/python` (`Python 3.10.6`, `STEPMIND_BACKEND=rjob`, creator `i-fengyicheng`).
- **Protocol:** `5` warmup + `10` measured steps × `3` repetitions; `preserve_all_samples=True`, `trimming=False`, `scaling=False`, `deterministic_backward=True` (`train_step` scope), `compute_error_limit=0.05`, `simulated_step_error_limit=0.10`.
- **Cloud artifacts (`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`):**
  - `expert_replicas` native (`20261120qwennativedet_local`): `target_qwen_expert_replicas_native_timing_20261120qwennativedet_local/`
  - `tensor_parallel` native (`20261120qwennativedet_local`): `target_qwen_tensor_parallel_native_timing_20261120qwennativedet_local/`
  - `expert_replicas` fake (`20261120qwenformal3`): `target_qwen_expert_replicas_timing_20261120qwenformal3/`
  - `tensor_parallel` fake (`20261120qwenformal3`): `target_qwen_tensor_parallel_timing_20261120qwenformal3/`
  - Admissions & formal Q6: `target_qwen_expert_replicas_q6_20261120qwen{admission_expert_v3,formalq6_expert_v3}/`, `target_qwen_tensor_parallel_q6_20261120qwen{admission_tp_v3,formalq6_tp_v3}/`

```bash
export KUBEBRAIN_WORKSPACE_NAME=ws-7fb014dfb4e3d7fe KUBEBRAIN_NAMESPACE=shai-core KUBEBRAIN_CLUSTER_ENTRY=https://platform.shaipower.com
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
export STEPMIND_BACKEND=rjob

# 1-H800 fake rank matrix (8 ranks x 12 commands per case; distinct H800 nodes)
/data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py \
  --case <expert_replicas|tensor_parallel> --marker 20261120qwenformal3 --rank <0..7>
/data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/release_target_dense_timing_matrix.py \
  --case <expert_replicas|tensor_parallel> --marker 20261120qwenformal3 --rank <0..7> --owner-exit-code 0

# 0-GPU CPU admissions
/data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py \
  --kind admission --case <expert_replicas|tensor_parallel> --marker 20261120qwenadmission_<expert|tp>_v3

# 0-GPU CPU formal Q6 evaluations
/data/ycfeng/tmp/stepmind-env/bin/python -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py \
  --kind formal --case <expert_replicas|tensor_parallel> --native-marker 20261120qwennativedet_local \
  --marker 20261120qwenformalq6_<expert|tp>_v3 \
  --fake-residual-policy /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_<case>_fake_residual_policy_20261120.json
```

### RJob execution and release audit (all 23 jobs in the `20261120qwenformal3` verification chain)

| Role | Job ID | Node | Resources | Terminal / Exits / Restarts | Window (UTC) | Source / Release Integrity |
| --- | --- | --- | --- | --- | --- | --- |
| Native `exp` `local` | `exp-1120-090447-328853` | `gpu-h800-0096.host.platform.shaipower.com` | 8 H800, 64 CPU, 256 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T01:08:47Z` – `2026-11-20T01:42:08Z` | 1687 sources `unchanged=True`, `released=True`, `6/6 PASS` |
| Native `tp` `local` | `exp-1120-094248-143869` | `gpu-h800-0204.host.platform.shaipower.com` | 8 H800, 64 CPU, 256 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T01:43:09Z` – `2026-11-20T02:23:56Z` | 1687 sources `unchanged=True`, `released=True`, `6/6 PASS` |
| `expert` r0 | `exp-1120-115322-256189` | `gpu-h800-0326.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:13:10Z` – `2026-11-20T04:43:07Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `expert` r1 | `exp-1120-075952-476463` | `gpu-h800-0329.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-19T23:59:53Z` – `2026-11-20T00:29:00Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `expert` r2 | `exp-1120-121623-510107` | `gpu-h800-0133.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:16:42Z` – `2026-11-20T04:46:32Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `expert` r3 | `exp-1120-121729-443578` | `gpu-h800-0019.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:36:40Z` – `2026-11-20T05:09:34Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `expert` r4 | `exp-1120-124136-990495` | `gpu-h800-0173.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:46:18Z` – `2026-11-20T05:16:47Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `expert` r5 | `exp-1120-124755-271579` | `gpu-h800-0298.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:48:10Z` – `2026-11-20T05:18:33Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `expert` r6 | `exp-1120-125032-383903` | `gpu-h800-0326.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:50:48Z` – `2026-11-20T05:20:01Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `expert` r7 | `exp-1120-125220-464973` | `gpu-h800-0535.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:52:27Z` – `2026-11-20T05:20:41Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `tp` r0 | `exp-1120-080116-478303` | `gpu-h800-0550.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T00:01:28Z` – `2026-11-20T00:33:09Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `tp` r1 | `exp-1120-125344-154884` | `gpu-h800-0195.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:54:16Z` – `2026-11-20T05:27:20Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `tp` r2 | `exp-1120-125511-060268` | `gpu-h800-0133.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T04:58:52Z` – `2026-11-20T05:30:33Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `tp` r3 (stopped) | `exp-1120-130053-475214` | `None` | 1 H800, 8 CPU, 128 GB | `Stopped`, exits `None`, restarts `[]`, owner `None` | `2026-11-20T05:00:53.470380+00:00` | 1682 sources `unchanged=True`, `released=False`; unscheduled stale `NotIn`, stopped before cmd 0 |
| `tp` r3 (rerouted) | `exp-1120-161657-199666` | `gpu-h800-0329.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T08:17:09Z` – `2026-11-20T08:49:24Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `tp` r4 | `exp-1120-133402-934510` | `gpu-h800-0326.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T05:34:06Z` – `2026-11-20T06:06:12Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `tp` r5 | `exp-1120-133451-248127` | `gpu-h800-0133.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T05:34:52Z` – `2026-11-20T06:07:25Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `tp` r6 | `exp-1120-133542-005738` | `gpu-h800-0329.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T05:55:07Z` – `2026-11-20T06:29:12Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `tp` r7 | `exp-1120-140727-017279` | `gpu-h800-0326.host.platform.shaipower.com` | 1 H800, 8 CPU, 128 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T06:08:31Z` – `2026-11-20T06:41:36Z` | 1682 sources `unchanged=True`, `released=True`, `12/12 PASS` |
| `expert` adm v3 | `exp-1120-132352-530999` | `cpu-0121.host.platform.shaipower.com` | 0 H800, 4 CPU, 64 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T05:23:55Z` – `2026-11-20T05:24:44Z` | 1827 sources `unchanged=True`, `released=True`, `10/10 PASS` |
| `expert` Q6 v3 | `exp-1120-132404-366551` | `cpu-0113.host.platform.basemind.com` | 0 H800, 4 CPU, 64 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T05:24:07Z` – `2026-11-20T06:14:38Z` | 1815 sources `unchanged=True`, `released=True`, `q6_complete=True` |
| `tp` adm v3 | `exp-1120-165040-797313` | `cpu-0122.host.platform.basemind.com` | 0 H800, 4 CPU, 64 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T08:50:44Z` – `2026-11-20T08:52:39Z` | 1827 sources `unchanged=True`, `released=True`, `10/10 PASS` |
| `tp` Q6 v3 | `exp-1120-165044-947336` | `cpu-0122.host.platform.basemind.com` | 0 H800, 4 CPU, 64 GB | `Succeeded`, exits `[0]`, restarts `[0]`, owner `0` | `2026-11-20T08:50:47Z` – `2026-11-20T09:55:10Z` | 1815 sources `unchanged=True`, `released=True`, `q6_complete=True` |

Every GPU rank command (`96` `expert_replicas` + `96` `tensor_parallel` = `192/192` commands) verified exact replay identity (`15` steps, `120` pipeline receives, `15` strict reductions, exact MoE snapshots & `parallel_replay`, `0/0` records in `off`/`nvtx`, and exact coarse/PP trace counts in `on`/`on_nvtx`).

## Phase mapping and launch-provenance residual policies

Accepted CMD-to-phase mapping (identical across both Qwen cases):

- `forward`: `{"forward_step", "get_batch", "loss_func"}`
- `backward`: `{"backward_step", "dp_allreduce", "ep_allreduce", "finalize_model_grads", "tp_allreduce"}`
- `optimizer`: `{"optimizer_step"}`
- `compute_total_scope`: Existing CMD-owned compute GPU-active union over the complete step; all 18 out-of-CMD residual provenance groups are excluded from phases and totals (`0` unexplained activities, `0` orphans across `1,440/1,440` samples).

### `expert_replicas` residual policies (`720/720` samples qualified: `240` native + `240` `fake_nvtx` + `240` `fake_on_nvtx`)

- **Native per-sample residual totals:** Stage 0 (`ranks 0..3`, `79` activities = `62` kernels + `17` memcpy) active median **`0.096144 ms`** (`0.093248..0.098660 ms`); Stage 1 (`ranks 4..7`, `34` activities = `25` kernels + `9` memcpy) active median **`0.046430 ms`** (`0.044928..0.048317 ms`).
- **Fake `on_nvtx` per-sample residual totals:** Stage 0 active median **`0.095775 ms`** (`0.093380..0.098464 ms`); Stage 1 active median **`0.046975 ms`** (`0.045569..0.049120 ms`). `fake_nvtx` matches within `< 0.0002 ms`.

| Residual Group (18 `exact_ranges` Groups) | Position | Act | Required NVTX Ranges (`exact_ranges=True`) | Stage 0 / Stage 1 Count | Native Active Med (Min..Max ms) | Fake `on_nvtx` Active Med (Min..Max ms) | Fake `nvtx` Active Med (ms) |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `token_or_step_zeros_empty` | `before_forward` | `kernel` | `aten::empty`, `aten::fill_`, `aten::zeros` | `k:1` / `k:1` | 0.000992 (0.000960..0.001312) | 0.001024 (0.000960..0.001408) | 0.001056 |
| `token_or_step_zeros_zero` | `before_forward` | `kernel` | `aten::fill_`, `aten::zero_`, `aten::zeros` | `k:1` / `k:1` | 0.000992 (0.000960..0.001632) | 0.000992 (0.000960..0.001184) | 0.000992 |
| `stage0_moe_loss_scale_ones_alloc` | `before_optimizer` | `kernel` | `aten::empty`, `aten::fill_`, `aten::ones` | `k:8` / `0` | 0.003936 (0.000000..0.008480) | 0.003904 (0.000000..0.008320) | 0.003921 |
| `stage0_moe_loss_scale_ones_fill` | `before_optimizer` | `kernel` | `aten::fill_`, `aten::ones` | `k:8` / `0` | 0.003936 (0.000000..0.008095) | 0.003920 (0.000000..0.008128) | 0.003920 |
| `stage0_moe_loss_scale_mul` | `before_optimizer` | `kernel` | `aten::mul` | `k:16` / `0` | 0.009857 (0.000000..0.021856) | 0.009776 (0.000000..0.021601) | 0.009872 |
| `stage0_moe_loss_scale_div` | `before_optimizer` | `kernel` | `aten::div` | `k:8` / `0` | 0.004608 (0.000000..0.010144) | 0.004592 (0.000000..0.010336) | 0.004576 |
| `stage0_moe_loss_scale_copy` | `before_optimizer` | `memcpy` | `aten::copy_` | `m:8` / `0` | 0.004416 (0.000000..0.010560) | 0.004257 (0.000000..0.010016) | 0.004288 |
| `token_accumulation` | `before_optimizer` | `kernel` | `aten::add_` | `k:8` / `k:8` | 0.010800 (0.010240..0.012160) | 0.010927 (0.010240..0.012032) | 0.010992 |
| `microbatch_scalar_buffer_fill` | `before_optimizer` | `kernel` | `aten::empty`, `aten::fill_` | `k:8` / `k:8` | 0.007968 (0.007776..0.008160) | 0.007999 (0.007809..0.008096) | 0.007999 |
| `pre_optimizer_scalar_construct_kernel` | `before_optimizer` | `kernel` | `aten::_to_copy`, `aten::empty_strided`, `aten::fill_`, `aten::to` | `k:2` / `k:2` | 0.002304 (0.001984..0.002592) | 0.002016 (0.001952..0.002400) | 0.002016 |
| `pre_optimizer_scalar_construct_memcpy` | `before_optimizer` | `memcpy` | `aten::_to_copy`, `aten::copy_`, `aten::to` | `m:2` / `m:2` | 0.001568 (0.001408..0.003423) | 0.001472 (0.001408..0.002816) | 0.001472 |
| `pre_optimizer_scalar_read` | `before_optimizer` | `memcpy` | `aten::_local_scalar_dense`, `aten::item` | `m:2` / `m:2` | 0.004896 (0.004704..0.006432) | 0.005248 (0.004735..0.005663) | 0.005216 |
| `post_optimizer_scalar_construct_kernel` | `after_optimizer` | `kernel` | `aten::_to_copy`, `aten::empty_strided`, `aten::fill_`, `aten::to` | `k:2` / `k:2` | 0.001984 (0.001920..0.002144) | 0.001984 (0.001951..0.002176) | 0.001984 |
| `post_optimizer_scalar_construct_memcpy` | `after_optimizer` | `memcpy` | `aten::_to_copy`, `aten::copy_`, `aten::to` | `m:2` / `m:2` | 0.001568 (0.001408..0.002496) | 0.001472 (0.001407..0.003423) | 0.001472 |
| `post_optimizer_scalar_read` | `after_optimizer` | `memcpy` | `aten::_local_scalar_dense`, `aten::item` | `m:3` / `m:3` | 0.006848 (0.006528..0.007232) | 0.006880 (0.006528..0.007232) | 0.006880 |
| `last_stage_loss_reporting_vstack` | `after_optimizer` | `kernel` | `aten::cat`, `aten::vstack` | `0` / `k:1` | 0.000784 (0.000000..0.001984) | 0.000800 (0.000000..0.002016) | 0.000784 |
| `last_stage_loss_reporting_sum` | `after_optimizer` | `kernel` | `aten::sum` | `0` / `k:1` | 0.001568 (0.000000..0.003968) | 0.001568 (0.000000..0.004096) | 0.001551 |
| `last_stage_loss_reporting_div` | `after_optimizer` | `kernel` | `aten::div` | `0` / `k:1` | 0.000575 (0.000000..0.001472) | 0.000575 (0.000000..0.001632) | 0.000576 |

### `tensor_parallel` residual policies (`720/720` samples qualified: `240` native + `240` `fake_nvtx` + `240` `fake_on_nvtx`)

- **Native per-sample residual totals:** Stage 0 (`ranks 0..3`, `79` activities = `62` kernels + `17` memcpy) active median **`0.096319 ms`** (`0.094110..0.099007 ms`); Stage 1 (`ranks 4..7`, `34` activities = `25` kernels + `9` memcpy) active median **`0.046079 ms`** (`0.044608..0.049055 ms`).
- **Fake `on_nvtx` per-sample residual totals:** Stage 0 active median **`0.094684 ms`** (`0.092513..0.096736 ms`); Stage 1 active median **`0.047040 ms`** (`0.045311..0.049440 ms`). `fake_nvtx` matches within `< 0.0002 ms`.

| Residual Group (18 `exact_ranges` Groups) | Position | Act | Required NVTX Ranges (`exact_ranges=True`) | Stage 0 / Stage 1 Count | Native Active Med (Min..Max ms) | Fake `on_nvtx` Active Med (Min..Max ms) | Fake `nvtx` Active Med (ms) |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| `token_or_step_zeros_empty` | `before_forward` | `kernel` | `aten::empty`, `aten::fill_`, `aten::zeros` | `k:1` / `k:1` | 0.001024 (0.000960..0.001280) | 0.001055 (0.000960..0.001824) | 0.001025 |
| `token_or_step_zeros_zero` | `before_forward` | `kernel` | `aten::fill_`, `aten::zero_`, `aten::zeros` | `k:1` / `k:1` | 0.000992 (0.000959..0.001279) | 0.000992 (0.000960..0.001248) | 0.000992 |
| `stage0_moe_loss_scale_ones_alloc` | `before_optimizer` | `kernel` | `aten::empty`, `aten::fill_`, `aten::ones` | `k:8` / `0` | 0.003935 (0.000000..0.008320) | 0.003920 (0.000000..0.008160) | 0.003936 |
| `stage0_moe_loss_scale_ones_fill` | `before_optimizer` | `kernel` | `aten::fill_`, `aten::ones` | `k:8` / `0` | 0.003952 (0.000000..0.008128) | 0.003951 (0.000000..0.008065) | 0.003920 |
| `stage0_moe_loss_scale_mul` | `before_optimizer` | `kernel` | `aten::mul` | `k:16` / `0` | 0.010110 (0.000000..0.021856) | 0.010129 (0.000000..0.021665) | 0.010127 |
| `stage0_moe_loss_scale_div` | `before_optimizer` | `kernel` | `aten::div` | `k:8` / `0` | 0.004607 (0.000000..0.010240) | 0.004560 (0.000000..0.010112) | 0.004592 |
| `stage0_moe_loss_scale_copy` | `before_optimizer` | `memcpy` | `aten::copy_` | `m:8` / `0` | 0.004112 (0.000000..0.010336) | 0.004047 (0.000000..0.009888) | 0.004032 |
| `token_accumulation` | `before_optimizer` | `kernel` | `aten::add_` | `k:8` / `k:8` | 0.011169 (0.010271..0.012000) | 0.011008 (0.010272..0.012160) | 0.011007 |
| `microbatch_scalar_buffer_fill` | `before_optimizer` | `kernel` | `aten::empty`, `aten::fill_` | `k:8` / `k:8` | 0.007999 (0.007871..0.008224) | 0.007968 (0.007840..0.008128) | 0.007968 |
| `pre_optimizer_scalar_construct_kernel` | `before_optimizer` | `kernel` | `aten::_to_copy`, `aten::empty_strided`, `aten::fill_`, `aten::to` | `k:2` / `k:2` | 0.002016 (0.001952..0.002336) | 0.002016 (0.001952..0.002272) | 0.002016 |
| `pre_optimizer_scalar_construct_memcpy` | `before_optimizer` | `memcpy` | `aten::_to_copy`, `aten::copy_`, `aten::to` | `m:2` / `m:2` | 0.001697 (0.001408..0.002848) | 0.001504 (0.001408..0.002688) | 0.001680 |
| `pre_optimizer_scalar_read` | `before_optimizer` | `memcpy` | `aten::_local_scalar_dense`, `aten::item` | `m:2` / `m:2` | 0.004928 (0.004383..0.006305) | 0.004960 (0.004320..0.006080) | 0.004976 |
| `post_optimizer_scalar_construct_kernel` | `after_optimizer` | `kernel` | `aten::_to_copy`, `aten::empty_strided`, `aten::fill_`, `aten::to` | `k:2` / `k:2` | 0.001984 (0.001952..0.002208) | 0.001984 (0.001951..0.002048) | 0.001984 |
| `post_optimizer_scalar_construct_memcpy` | `after_optimizer` | `memcpy` | `aten::_to_copy`, `aten::copy_`, `aten::to` | `m:2` / `m:2` | 0.001696 (0.001407..0.003744) | 0.001664 (0.001408..0.002400) | 0.001664 |
| `post_optimizer_scalar_read` | `after_optimizer` | `memcpy` | `aten::_local_scalar_dense`, `aten::item` | `m:3` / `m:3` | 0.006912 (0.006495..0.007456) | 0.006817 (0.006464..0.008096) | 0.006816 |
| `last_stage_loss_reporting_vstack` | `after_optimizer` | `kernel` | `aten::cat`, `aten::vstack` | `0` / `k:1` | 0.000752 (0.000000..0.001856) | 0.000784 (0.000000..0.001888) | 0.000784 |
| `last_stage_loss_reporting_sum` | `after_optimizer` | `kernel` | `aten::sum` | `0` / `k:1` | 0.001569 (0.000000..0.003904) | 0.001600 (0.000000..0.003936) | 0.001584 |
| `last_stage_loss_reporting_div` | `after_optimizer` | `kernel` | `aten::div` | `0` / `k:1` | 0.000575 (0.000000..0.001344) | 0.000575 (0.000000..0.001600) | 0.000576 |

## Compute GPU-active accuracy: `expert_replicas` (`fake_on_nvtx` vs `native_reference`, `active_ms <= 5.00%`)

### All 96 primary per-repetition, per-rank, per-phase verdicts (`88/96 PASS`)

| Rep | Rank | Stage | Phase | Native Actual (ms) | Actual Min..Max (ms) | Fake Predicted (ms) | Pred Min..Max (ms) | Abs Error (ms) | Rel Error (%) | Verdict |
| ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| 0 | 0 | 0 | `total` | 60.789138 | 58.898..61.530 | 61.879312 | 61.139..62.690 | 1.090174 | 1.793370% | `PASS` |
| 0 | 0 | 0 | `forward` | 24.086921 | 23.721..24.368 | 24.327458 | 24.103..24.578 | 0.240537 | 0.998619% | `PASS` |
| 0 | 0 | 0 | `backward` | 32.119512 | 30.114..32.590 | 32.874342 | 32.352..33.429 | 0.754831 | 2.350070% | `PASS` |
| 0 | 0 | 0 | `optimizer` | 4.684388 | 4.680..4.695 | 4.688821 | 4.684..4.696 | 0.004432 | 0.094612% | `PASS` |
| 0 | 1 | 0 | `total` | 59.222268 | 58.005..60.829 | 61.216819 | 60.507..62.104 | 1.994552 | 3.367908% | `PASS` |
| 0 | 1 | 0 | `forward` | 23.685073 | 23.423..23.917 | 24.068776 | 23.824..24.335 | 0.383703 | 1.620020% | `PASS` |
| 0 | 1 | 0 | `backward` | 30.821841 | 29.897..32.402 | 32.456699 | 31.984..33.070 | 1.634857 | 5.304216% | `FAIL` |
| 0 | 1 | 0 | `optimizer` | 4.697100 | 4.683..4.709 | 4.689153 | 4.678..4.702 | 0.007947 | 0.169200% | `PASS` |
| 0 | 2 | 0 | `total` | 60.203672 | 58.244..61.808 | 61.862252 | 60.914..63.050 | 1.658580 | 2.754948% | `PASS` |
| 0 | 2 | 0 | `forward` | 23.684587 | 23.476..24.338 | 24.299355 | 24.007..24.663 | 0.614768 | 2.595648% | `PASS` |
| 0 | 2 | 0 | `backward` | 31.549070 | 30.058..32.942 | 32.862573 | 32.220..33.700 | 1.313502 | 4.163364% | `PASS` |
| 0 | 2 | 0 | `optimizer` | 4.689442 | 4.674..4.697 | 4.687041 | 4.677..4.704 | 0.002401 | 0.051200% | `PASS` |
| 0 | 3 | 0 | `total` | 60.524514 | 59.228..60.900 | 61.109075 | 60.044..62.255 | 0.584561 | 0.965825% | `PASS` |
| 0 | 3 | 0 | `forward` | 23.955154 | 23.534..24.112 | 24.029726 | 23.716..24.364 | 0.074571 | 0.311294% | `PASS` |
| 0 | 3 | 0 | `backward` | 31.792423 | 31.002..32.349 | 32.382669 | 31.623..33.201 | 0.590245 | 1.856559% | `PASS` |
| 0 | 3 | 0 | `optimizer` | 4.691164 | 4.677..4.697 | 4.701577 | 4.691..4.705 | 0.010413 | 0.221970% | `PASS` |
| 0 | 4 | 1 | `total` | 60.224336 | 58.850..60.988 | 60.741654 | 59.904..61.814 | 0.517317 | 0.858984% | `PASS` |
| 0 | 4 | 1 | `forward` | 25.261954 | 25.049..25.611 | 25.444615 | 25.191..25.766 | 0.182661 | 0.723070% | `PASS` |
| 0 | 4 | 1 | `backward` | 30.305801 | 29.120..30.682 | 30.611012 | 30.026..31.352 | 0.305211 | 1.007104% | `PASS` |
| 0 | 4 | 1 | `optimizer` | 4.686803 | 4.681..4.702 | 4.691159 | 4.687..4.695 | 0.004356 | 0.092952% | `PASS` |
| 0 | 5 | 1 | `total` | 59.467518 | 58.928..60.807 | 60.520902 | 59.422..61.546 | 1.053384 | 1.771359% | `PASS` |
| 0 | 5 | 1 | `forward` | 25.067076 | 24.858..25.449 | 25.398550 | 25.033..25.665 | 0.331474 | 1.322346% | `PASS` |
| 0 | 5 | 1 | `backward` | 29.862230 | 29.221..30.759 | 30.428607 | 29.689..31.191 | 0.566377 | 1.896633% | `PASS` |
| 0 | 5 | 1 | `optimizer` | 4.702428 | 4.693..4.710 | 4.689293 | 4.679..4.699 | 0.013134 | 0.279313% | `PASS` |
| 0 | 6 | 1 | `total` | 60.147165 | 58.441..61.790 | 61.032186 | 60.426..62.362 | 0.885021 | 1.471426% | `PASS` |
| 0 | 6 | 1 | `forward` | 25.243292 | 24.743..25.719 | 25.563751 | 25.371..25.958 | 0.320459 | 1.269482% | `PASS` |
| 0 | 6 | 1 | `backward` | 30.207403 | 29.020..31.386 | 30.787687 | 30.370..31.707 | 0.580284 | 1.921001% | `PASS` |
| 0 | 6 | 1 | `optimizer` | 4.686453 | 4.675..4.702 | 4.690204 | 4.685..4.698 | 0.003751 | 0.080039% | `PASS` |
| 0 | 7 | 1 | `total` | 59.410986 | 58.174..61.201 | 60.516085 | 59.493..62.058 | 1.105099 | 1.860091% | `PASS` |
| 0 | 7 | 1 | `forward` | 25.140619 | 24.770..25.533 | 25.364911 | 24.995..25.805 | 0.224292 | 0.892150% | `PASS` |
| 0 | 7 | 1 | `backward` | 29.598624 | 28.715..30.957 | 30.457688 | 29.807..31.557 | 0.859064 | 2.902376% | `PASS` |
| 0 | 7 | 1 | `optimizer` | 4.702915 | 4.689..4.711 | 4.690684 | 4.676..4.700 | 0.012232 | 0.260094% | `PASS` |
| 1 | 0 | 0 | `total` | 60.776004 | 59.637..61.887 | 61.861954 | 61.116..62.675 | 1.085950 | 1.786808% | `PASS` |
| 1 | 0 | 0 | `forward` | 24.063572 | 23.684..24.421 | 24.319101 | 24.077..24.561 | 0.255529 | 1.061889% | `PASS` |
| 1 | 0 | 0 | `backward` | 32.232930 | 30.898..32.786 | 32.854179 | 32.341..33.424 | 0.621249 | 1.927374% | `PASS` |
| 1 | 0 | 0 | `optimizer` | 4.687987 | 4.676..4.693 | 4.691999 | 4.683..4.711 | 0.004012 | 0.085591% | `PASS` |
| 1 | 1 | 0 | `total` | 58.473739 | 57.875..61.097 | 61.249553 | 60.570..62.153 | 2.775814 | 4.747111% | `PASS` |
| 1 | 1 | 0 | `forward` | 23.372377 | 23.097..23.781 | 24.074233 | 23.848..24.347 | 0.701857 | 3.002934% | `PASS` |
| 1 | 1 | 0 | `backward` | 30.504299 | 29.903..32.637 | 32.485368 | 32.022..33.107 | 1.981069 | 6.494393% | `FAIL` |
| 1 | 1 | 0 | `optimizer` | 4.692619 | 4.679..4.699 | 4.691116 | 4.684..4.699 | 0.001503 | 0.032029% | `PASS` |
| 1 | 2 | 0 | `total` | 61.184451 | 60.735..61.912 | 61.844111 | 60.896..63.053 | 0.659660 | 1.078150% | `PASS` |
| 1 | 2 | 0 | `forward` | 24.256629 | 23.935..24.622 | 24.300755 | 24.018..24.665 | 0.044125 | 0.181911% | `PASS` |
| 1 | 2 | 0 | `backward` | 32.148339 | 32.006..32.901 | 32.849552 | 32.196..33.699 | 0.701212 | 2.181176% | `PASS` |
| 1 | 2 | 0 | `optimizer` | 4.685826 | 4.674..4.691 | 4.684253 | 4.678..4.694 | 0.001573 | 0.033559% | `PASS` |
| 1 | 3 | 0 | `total` | 57.789051 | 56.599..60.192 | 61.151619 | 60.115..62.294 | 3.362568 | 5.818695% | `FAIL` |
| 1 | 3 | 0 | `forward` | 23.145743 | 22.925..23.730 | 24.033326 | 23.734..24.370 | 0.887583 | 3.834755% | `PASS` |
| 1 | 3 | 0 | `backward` | 30.122844 | 28.832..31.766 | 32.424989 | 31.665..33.230 | 2.302145 | 7.642524% | `FAIL` |
| 1 | 3 | 0 | `optimizer` | 4.692952 | 4.677..4.700 | 4.697517 | 4.690..4.730 | 0.004565 | 0.097263% | `PASS` |
| 1 | 4 | 1 | `total` | 60.321649 | 59.144..60.711 | 60.753597 | 59.868..61.801 | 0.431948 | 0.716075% | `PASS` |
| 1 | 4 | 1 | `forward` | 25.317628 | 25.020..25.608 | 25.435507 | 25.168..25.765 | 0.117880 | 0.465602% | `PASS` |
| 1 | 4 | 1 | `backward` | 30.225769 | 29.428..30.719 | 30.615141 | 30.008..31.344 | 0.389371 | 1.288209% | `PASS` |
| 1 | 4 | 1 | `optimizer` | 4.685055 | 4.677..4.697 | 4.692420 | 4.685..4.706 | 0.007365 | 0.157202% | `PASS` |
| 1 | 5 | 1 | `total` | 58.990105 | 58.037..61.126 | 60.494513 | 59.445..61.516 | 1.504408 | 2.550272% | `PASS` |
| 1 | 5 | 1 | `forward` | 24.919356 | 24.580..25.551 | 25.394121 | 25.049..25.669 | 0.474764 | 1.905204% | `PASS` |
| 1 | 5 | 1 | `backward` | 29.460974 | 28.722..30.900 | 30.408667 | 29.706..31.159 | 0.947693 | 3.216772% | `PASS` |
| 1 | 5 | 1 | `optimizer` | 4.696826 | 4.688..4.712 | 4.691712 | 4.682..4.715 | 0.005114 | 0.108893% | `PASS` |
| 1 | 6 | 1 | `total` | 60.553405 | 59.569..61.384 | 60.999231 | 60.379..62.306 | 0.445826 | 0.736253% | `PASS` |
| 1 | 6 | 1 | `forward` | 25.385855 | 25.215..25.820 | 25.533840 | 25.372..25.927 | 0.147985 | 0.582943% | `PASS` |
| 1 | 6 | 1 | `backward` | 30.481707 | 29.660..30.871 | 30.771535 | 30.305..31.690 | 0.289829 | 0.950829% | `PASS` |
| 1 | 6 | 1 | `optimizer` | 4.691827 | 4.676..4.701 | 4.691390 | 4.685..4.701 | 0.000437 | 0.009303% | `PASS` |
| 1 | 7 | 1 | `total` | 59.317667 | 58.392..60.731 | 60.698077 | 59.741..62.314 | 1.380410 | 2.327149% | `PASS` |
| 1 | 7 | 1 | `forward` | 24.952362 | 24.697..25.284 | 25.442087 | 25.125..25.929 | 0.489725 | 1.962642% | `PASS` |
| 1 | 7 | 1 | `backward` | 29.793782 | 28.824..30.737 | 30.557075 | 29.923..31.701 | 0.763294 | 2.561924% | `PASS` |
| 1 | 7 | 1 | `optimizer` | 4.706339 | 4.696..4.714 | 4.695688 | 4.681..4.700 | 0.010651 | 0.226312% | `PASS` |
| 2 | 0 | 0 | `total` | 61.500459 | 60.686..62.270 | 61.825648 | 61.090..62.661 | 0.325190 | 0.528759% | `PASS` |
| 2 | 0 | 0 | `forward` | 24.202193 | 23.948..24.425 | 24.316819 | 24.083..24.566 | 0.114626 | 0.473620% | `PASS` |
| 2 | 0 | 0 | `backward` | 32.614466 | 32.053..33.162 | 32.824098 | 32.314..33.405 | 0.209632 | 0.642758% | `PASS` |
| 2 | 0 | 0 | `optimizer` | 4.685897 | 4.679..4.701 | 4.689374 | 4.677..4.701 | 0.003477 | 0.074201% | `PASS` |
| 2 | 1 | 0 | `total` | 57.126537 | 56.229..58.335 | 61.220365 | 60.489..62.112 | 4.093828 | 7.166246% | `FAIL` |
| 2 | 1 | 0 | `forward` | 22.899623 | 22.724..23.195 | 24.050898 | 23.816..24.328 | 1.151275 | 5.027485% | `FAIL` |
| 2 | 1 | 0 | `backward` | 29.486555 | 28.740..30.448 | 32.480750 | 31.988..33.085 | 2.994195 | 10.154440% | `FAIL` |
| 2 | 1 | 0 | `optimizer` | 4.690957 | 4.687..4.705 | 4.686907 | 4.681..4.700 | 0.004050 | 0.086326% | `PASS` |
| 2 | 2 | 0 | `total` | 59.109696 | 57.687..61.039 | 61.808300 | 60.815..63.040 | 2.698604 | 4.565416% | `PASS` |
| 2 | 2 | 0 | `forward` | 23.676893 | 23.444..24.559 | 24.295643 | 24.003..24.669 | 0.618750 | 2.613307% | `PASS` |
| 2 | 2 | 0 | `backward` | 30.475917 | 29.478..31.785 | 32.818175 | 32.129..33.681 | 2.342258 | 7.685603% | `FAIL` |
| 2 | 2 | 0 | `optimizer` | 4.685844 | 4.678..4.702 | 4.690117 | 4.676..4.699 | 0.004272 | 0.091168% | `PASS` |
| 2 | 3 | 0 | `total` | 60.894588 | 59.319..61.679 | 60.907624 | 59.850..62.055 | 0.013037 | 0.021409% | `PASS` |
| 2 | 3 | 0 | `forward` | 23.946555 | 23.647..24.184 | 23.905972 | 23.612..24.232 | 0.040582 | 0.169469% | `PASS` |
| 2 | 3 | 0 | `backward` | 32.245721 | 30.718..33.031 | 32.315723 | 31.529..33.119 | 0.070003 | 0.217092% | `PASS` |
| 2 | 3 | 0 | `optimizer` | 4.683338 | 4.673..4.699 | 4.699564 | 4.682..4.709 | 0.016225 | 0.346441% | `PASS` |
| 2 | 4 | 1 | `total` | 59.908241 | 58.833..60.563 | 60.726737 | 59.869..61.765 | 0.818496 | 1.366250% | `PASS` |
| 2 | 4 | 1 | `forward` | 25.261635 | 24.978..25.566 | 25.442615 | 25.181..25.757 | 0.180980 | 0.716422% | `PASS` |
| 2 | 4 | 1 | `backward` | 29.970246 | 29.166..30.365 | 30.597554 | 29.986..31.317 | 0.627309 | 2.093104% | `PASS` |
| 2 | 4 | 1 | `optimizer` | 4.684579 | 4.679..4.690 | 4.692102 | 4.688..4.709 | 0.007523 | 0.160591% | `PASS` |
| 2 | 5 | 1 | `total` | 59.777716 | 58.514..60.775 | 60.490854 | 59.417..61.470 | 0.713138 | 1.192983% | `PASS` |
| 2 | 5 | 1 | `forward` | 25.023043 | 24.731..25.336 | 25.386958 | 25.045..25.657 | 0.363914 | 1.454317% | `PASS` |
| 2 | 5 | 1 | `backward` | 30.057459 | 29.067..30.745 | 30.414504 | 29.673..31.121 | 0.357045 | 1.187875% | `PASS` |
| 2 | 5 | 1 | `optimizer` | 4.694045 | 4.682..4.703 | 4.691522 | 4.685..4.699 | 0.002522 | 0.053728% | `PASS` |
| 2 | 6 | 1 | `total` | 59.802136 | 59.148..61.731 | 60.981958 | 60.358..62.245 | 1.179823 | 1.972878% | `PASS` |
| 2 | 6 | 1 | `forward` | 25.273113 | 25.029..25.743 | 25.525475 | 25.348..25.899 | 0.252361 | 0.998537% | `PASS` |
| 2 | 6 | 1 | `backward` | 29.835400 | 29.325..31.295 | 30.761091 | 30.321..31.656 | 0.925691 | 3.102658% | `PASS` |
| 2 | 6 | 1 | `optimizer` | 4.687688 | 4.676..4.696 | 4.692896 | 4.683..4.704 | 0.005209 | 0.111110% | `PASS` |
| 2 | 7 | 1 | `total` | 60.179367 | 59.003..61.497 | 60.604186 | 59.626..62.232 | 0.424819 | 0.705921% | `PASS` |
| 2 | 7 | 1 | `forward` | 25.325920 | 24.804..25.785 | 25.399104 | 25.072..25.877 | 0.073184 | 0.288969% | `PASS` |
| 2 | 7 | 1 | `backward` | 30.193002 | 29.501..31.005 | 30.518770 | 29.868..31.669 | 0.325768 | 1.078952% | `PASS` |
| 2 | 7 | 1 | `optimizer` | 4.704979 | 4.689..4.708 | 4.686968 | 4.683..4.700 | 0.018011 | 0.382807% | `PASS` |

### `expert_replicas` 3-repetition descriptive compute summaries (`32` rank × phase rows, `descriptive_only=True`)

| Rank | Phase | Native 3-Rep Med (ms) | Native Min..Max (Range) | Fake 3-Rep Med (ms) | Fake Min..Max (Range) | Abs Error (ms) | Rel Error (%) | Verdict |
| ---: | --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| 0 | `backward` | 32.232930 | 32.120..32.614 (0.495) | 32.854179 | 32.824..32.874 (0.050) | 0.621249 | 1.927374% | `PASS` |
| 0 | `forward` | 24.086921 | 24.064..24.202 (0.139) | 24.319101 | 24.317..24.327 (0.011) | 0.232180 | 0.963924% | `PASS` |
| 0 | `optimizer` | 4.685897 | 4.684..4.688 (0.004) | 4.689374 | 4.689..4.692 (0.003) | 0.003477 | 0.074201% | `PASS` |
| 0 | `total` | 60.789138 | 60.776..61.500 (0.724) | 61.861954 | 61.826..61.879 (0.054) | 1.072815 | 1.764814% | `PASS` |
| 1 | `backward` | 30.504299 | 29.487..30.822 (1.335) | 32.480750 | 32.457..32.485 (0.029) | 1.976450 | 6.479252% | `FAIL` |
| 1 | `forward` | 23.372377 | 22.900..23.685 (0.785) | 24.068776 | 24.051..24.074 (0.023) | 0.696399 | 2.979584% | `PASS` |
| 1 | `optimizer` | 4.692619 | 4.691..4.697 (0.006) | 4.689153 | 4.687..4.691 (0.004) | 0.003467 | 0.073882% | `PASS` |
| 1 | `total` | 58.473739 | 57.127..59.222 (2.096) | 61.220365 | 61.217..61.250 (0.033) | 2.746626 | 4.697196% | `PASS` |
| 2 | `backward` | 31.549070 | 30.476..32.148 (1.672) | 32.849552 | 32.818..32.863 (0.044) | 1.300481 | 4.122090% | `PASS` |
| 2 | `forward` | 23.684587 | 23.677..24.257 (0.580) | 24.299355 | 24.296..24.301 (0.005) | 0.614768 | 2.595648% | `PASS` |
| 2 | `optimizer` | 4.685844 | 4.686..4.689 (0.004) | 4.687041 | 4.684..4.690 (0.006) | 0.001196 | 0.025534% | `PASS` |
| 2 | `total` | 60.203672 | 59.110..61.184 (2.075) | 61.844111 | 61.808..61.862 (0.054) | 1.640439 | 2.724815% | `PASS` |
| 3 | `backward` | 31.792423 | 30.123..32.246 (2.123) | 32.382669 | 32.316..32.425 (0.109) | 0.590245 | 1.856559% | `PASS` |
| 3 | `forward` | 23.946555 | 23.146..23.955 (0.809) | 24.029726 | 23.906..24.033 (0.127) | 0.083171 | 0.347319% | `PASS` |
| 3 | `optimizer` | 4.691164 | 4.683..4.693 (0.010) | 4.699564 | 4.698..4.702 (0.004) | 0.008399 | 0.179049% | `PASS` |
| 3 | `total` | 60.524514 | 57.789..60.895 (3.106) | 61.109075 | 60.908..61.152 (0.244) | 0.584561 | 0.965825% | `PASS` |
| 4 | `backward` | 30.225769 | 29.970..30.306 (0.336) | 30.611012 | 30.598..30.615 (0.018) | 0.385242 | 1.274548% | `PASS` |
| 4 | `forward` | 25.261954 | 25.262..25.318 (0.056) | 25.442615 | 25.436..25.445 (0.009) | 0.180661 | 0.715153% | `PASS` |
| 4 | `optimizer` | 4.685055 | 4.685..4.687 (0.002) | 4.692102 | 4.691..4.692 (0.001) | 0.007047 | 0.150404% | `PASS` |
| 4 | `total` | 60.224336 | 59.908..60.322 (0.413) | 60.741654 | 60.727..60.754 (0.027) | 0.517317 | 0.858984% | `PASS` |
| 5 | `backward` | 29.862230 | 29.461..30.057 (0.596) | 30.414504 | 30.409..30.429 (0.020) | 0.552274 | 1.849406% | `PASS` |
| 5 | `forward` | 25.023043 | 24.919..25.067 (0.148) | 25.394121 | 25.387..25.399 (0.012) | 0.371077 | 1.482943% | `PASS` |
| 5 | `optimizer` | 4.696826 | 4.694..4.702 (0.008) | 4.691522 | 4.689..4.692 (0.002) | 0.005304 | 0.112917% | `PASS` |
| 5 | `total` | 59.467518 | 58.990..59.778 (0.788) | 60.494513 | 60.491..60.521 (0.030) | 1.026995 | 1.726986% | `PASS` |
| 6 | `backward` | 30.207403 | 29.835..30.482 (0.646) | 30.771535 | 30.761..30.788 (0.027) | 0.564133 | 1.867532% | `PASS` |
| 6 | `forward` | 25.273113 | 25.243..25.386 (0.143) | 25.533840 | 25.525..25.564 (0.038) | 0.260727 | 1.031638% | `PASS` |
| 6 | `optimizer` | 4.687688 | 4.686..4.692 (0.005) | 4.691390 | 4.690..4.693 (0.003) | 0.003703 | 0.078983% | `PASS` |
| 6 | `total` | 60.147165 | 59.802..60.553 (0.751) | 60.999231 | 60.982..61.032 (0.050) | 0.852066 | 1.416636% | `PASS` |
| 7 | `backward` | 29.793782 | 29.599..30.193 (0.594) | 30.518770 | 30.458..30.557 (0.099) | 0.724988 | 2.433355% | `PASS` |
| 7 | `forward` | 25.140619 | 24.952..25.326 (0.374) | 25.399104 | 25.365..25.442 (0.077) | 0.258485 | 1.028159% | `PASS` |
| 7 | `optimizer` | 4.704979 | 4.703..4.706 (0.003) | 4.690684 | 4.687..4.696 (0.009) | 0.014295 | 0.303838% | `PASS` |
| 7 | `total` | 59.410986 | 59.318..60.179 (0.862) | 60.604186 | 60.516..60.698 (0.182) | 1.193199 | 2.008382% | `PASS` |

## Compute GPU-active accuracy: `tensor_parallel` (`fake_on_nvtx` vs `native_reference`, `active_ms <= 5.00%`)

### All 96 primary per-repetition, per-rank, per-phase verdicts (`85/96 PASS`)

| Rep | Rank | Stage | Phase | Native Actual (ms) | Actual Min..Max (ms) | Fake Predicted (ms) | Pred Min..Max (ms) | Abs Error (ms) | Rel Error (%) | Verdict |
| ---: | ---: | ---: | --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| 0 | 0 | 0 | `total` | 53.534887 | 52.325..54.391 | 54.128352 | 53.249..55.032 | 0.593465 | 1.108557% | `PASS` |
| 0 | 0 | 0 | `forward` | 24.642289 | 24.338..24.922 | 24.479439 | 24.180..24.778 | 0.162850 | 0.660858% | `PASS` |
| 0 | 0 | 0 | `backward` | 26.316039 | 25.454..27.118 | 27.128962 | 26.532..27.715 | 0.812923 | 3.089078% | `PASS` |
| 0 | 0 | 0 | `optimizer` | 2.537010 | 2.533..2.545 | 2.537430 | 2.525..2.549 | 0.000420 | 0.016535% | `PASS` |
| 0 | 1 | 0 | `total` | 51.066312 | 50.081..51.636 | 54.347633 | 53.414..55.250 | 3.281321 | 6.425607% | `FAIL` |
| 0 | 1 | 0 | `forward` | 23.510131 | 23.105..23.875 | 24.568084 | 24.233..24.895 | 1.057953 | 4.499988% | `PASS` |
| 0 | 1 | 0 | `backward` | 24.971041 | 24.436..25.256 | 27.242398 | 26.643..27.811 | 2.271358 | 9.095967% | `FAIL` |
| 0 | 1 | 0 | `optimizer` | 2.539832 | 2.530..2.549 | 2.538496 | 2.534..2.546 | 0.001335 | 0.052582% | `PASS` |
| 0 | 2 | 0 | `total` | 51.453323 | 50.880..51.981 | 53.662901 | 52.982..54.535 | 2.209578 | 4.294334% | `PASS` |
| 0 | 2 | 0 | `forward` | 24.152432 | 23.926..24.426 | 24.316970 | 24.066..24.632 | 0.164537 | 0.681246% | `PASS` |
| 0 | 2 | 0 | `backward` | 24.770565 | 24.408..25.011 | 26.809099 | 26.373..27.366 | 2.038534 | 8.229663% | `FAIL` |
| 0 | 2 | 0 | `optimizer` | 2.542859 | 2.532..2.550 | 2.539934 | 2.531..2.546 | 0.002925 | 0.115008% | `PASS` |
| 0 | 3 | 0 | `total` | 52.661053 | 51.269..53.891 | 53.948808 | 53.189..54.806 | 1.287755 | 2.445364% | `PASS` |
| 0 | 3 | 0 | `forward` | 24.069941 | 23.791..24.429 | 24.422086 | 24.165..24.736 | 0.352145 | 1.463005% | `PASS` |
| 0 | 3 | 0 | `backward` | 25.940812 | 24.936..26.930 | 26.982118 | 26.482..27.525 | 1.041306 | 4.014161% | `PASS` |
| 0 | 3 | 0 | `optimizer` | 2.541164 | 2.532..2.546 | 2.541120 | 2.532..2.549 | 0.000043 | 0.001712% | `PASS` |
| 0 | 4 | 1 | `total` | 51.249143 | 50.336..52.314 | 52.174377 | 51.447..53.623 | 0.925234 | 1.805365% | `PASS` |
| 0 | 4 | 1 | `forward` | 24.341779 | 23.998..24.840 | 24.456817 | 24.166..24.955 | 0.115038 | 0.472597% | `PASS` |
| 0 | 4 | 1 | `backward` | 24.259087 | 23.792..24.949 | 25.171512 | 24.733..26.123 | 0.912425 | 3.761170% | `PASS` |
| 0 | 4 | 1 | `optimizer` | 2.540285 | 2.533..2.550 | 2.546958 | 2.537..2.558 | 0.006673 | 0.262687% | `PASS` |
| 0 | 5 | 1 | `total` | 50.887229 | 49.920..52.054 | 51.853320 | 51.168..53.130 | 0.966091 | 1.898495% | `PASS` |
| 0 | 5 | 1 | `forward` | 24.030721 | 23.733..24.560 | 24.298458 | 24.033..24.692 | 0.267737 | 1.114143% | `PASS` |
| 0 | 5 | 1 | `backward` | 24.280359 | 23.640..24.960 | 25.009839 | 24.582..25.883 | 0.729481 | 3.004406% | `PASS` |
| 0 | 5 | 1 | `optimizer` | 2.539181 | 2.532..2.549 | 2.549326 | 2.541..2.554 | 0.010145 | 0.399558% | `PASS` |
| 0 | 6 | 1 | `total` | 51.299802 | 50.485..52.171 | 52.617159 | 51.568..53.447 | 1.317357 | 2.567957% | `PASS` |
| 0 | 6 | 1 | `forward` | 24.362669 | 24.025..24.667 | 24.620531 | 24.252..24.885 | 0.257862 | 1.058431% | `PASS` |
| 0 | 6 | 1 | `backward` | 24.392762 | 23.914..24.964 | 25.446238 | 24.764..26.015 | 1.053476 | 4.318806% | `PASS` |
| 0 | 6 | 1 | `optimizer` | 2.545821 | 2.534..2.550 | 2.547975 | 2.542..2.552 | 0.002154 | 0.084609% | `PASS` |
| 0 | 7 | 1 | `total` | 52.338242 | 50.701..53.480 | 52.597147 | 51.528..53.466 | 0.258905 | 0.494677% | `PASS` |
| 0 | 7 | 1 | `forward` | 24.475457 | 24.101..24.824 | 24.606511 | 24.223..24.911 | 0.131055 | 0.535453% | `PASS` |
| 0 | 7 | 1 | `backward` | 25.295665 | 24.061..26.106 | 25.448439 | 24.754..26.011 | 0.152773 | 0.603949% | `PASS` |
| 0 | 7 | 1 | `optimizer` | 2.537897 | 2.527..2.550 | 2.544748 | 2.536..2.551 | 0.006851 | 0.269948% | `PASS` |
| 1 | 0 | 0 | `total` | 53.676532 | 52.507..54.270 | 54.296638 | 53.380..55.212 | 0.620106 | 1.155264% | `PASS` |
| 1 | 0 | 0 | `forward` | 24.575699 | 24.342..24.832 | 24.587455 | 24.246..24.902 | 0.011756 | 0.047836% | `PASS` |
| 1 | 0 | 0 | `backward` | 26.449514 | 25.589..27.109 | 27.177627 | 26.596..27.770 | 0.728113 | 2.752843% | `PASS` |
| 1 | 0 | 0 | `optimizer` | 2.544182 | 2.533..2.552 | 2.542849 | 2.530..2.551 | 0.001332 | 0.052374% | `PASS` |
| 1 | 1 | 0 | `total` | 51.926759 | 50.578..53.076 | 54.284677 | 53.404..55.178 | 2.357917 | 4.540852% | `PASS` |
| 1 | 1 | 0 | `forward` | 23.786654 | 23.445..24.057 | 24.551556 | 24.227..24.861 | 0.764902 | 3.215677% | `PASS` |
| 1 | 1 | 0 | `backward` | 25.505388 | 24.594..26.477 | 27.189889 | 26.642..27.773 | 1.684502 | 6.604495% | `FAIL` |
| 1 | 1 | 0 | `optimizer` | 2.539192 | 2.528..2.545 | 2.542636 | 2.534..2.550 | 0.003445 | 0.135653% | `PASS` |
| 1 | 2 | 0 | `total` | 52.832469 | 51.851..53.487 | 53.689539 | 52.947..54.540 | 0.857070 | 1.622242% | `PASS` |
| 1 | 2 | 0 | `forward` | 24.386238 | 24.066..24.545 | 24.334264 | 24.066..24.643 | 0.051973 | 0.213126% | `PASS` |
| 1 | 2 | 0 | `backward` | 25.907089 | 25.241..26.526 | 26.810771 | 26.336..27.358 | 0.903682 | 3.488165% | `PASS` |
| 1 | 2 | 0 | `optimizer` | 2.543713 | 2.539..2.555 | 2.543967 | 2.532..2.556 | 0.000255 | 0.010005% | `PASS` |
| 1 | 3 | 0 | `total` | 51.160234 | 50.888..52.466 | 53.741374 | 53.006..54.582 | 2.581140 | 5.045208% | `FAIL` |
| 1 | 3 | 0 | `forward` | 23.767158 | 23.624..24.199 | 24.327378 | 24.064..24.636 | 0.560220 | 2.357118% | `PASS` |
| 1 | 3 | 0 | `backward` | 24.810399 | 24.683..25.926 | 26.863367 | 26.396..27.419 | 2.052968 | 8.274627% | `FAIL` |
| 1 | 3 | 0 | `optimizer` | 2.537264 | 2.531..2.549 | 2.540398 | 2.527..2.552 | 0.003134 | 0.123519% | `PASS` |
| 1 | 4 | 1 | `total` | 51.076459 | 50.333..52.272 | 52.162332 | 51.428..53.620 | 1.085873 | 2.125975% | `PASS` |
| 1 | 4 | 1 | `forward` | 24.288117 | 24.022..24.882 | 24.467406 | 24.170..24.950 | 0.179289 | 0.738178% | `PASS` |
| 1 | 4 | 1 | `backward` | 24.342933 | 23.728..24.842 | 25.145838 | 24.709..26.139 | 0.802905 | 3.298310% | `PASS` |
| 1 | 4 | 1 | `optimizer` | 2.546028 | 2.543..2.549 | 2.548369 | 2.539..2.550 | 0.002341 | 0.091967% | `PASS` |
| 1 | 5 | 1 | `total` | 50.727142 | 49.953..51.948 | 51.869107 | 51.134..53.293 | 1.141965 | 2.251192% | `PASS` |
| 1 | 5 | 1 | `forward` | 23.943619 | 23.727..24.455 | 24.307818 | 24.023..24.810 | 0.364199 | 1.521069% | `PASS` |
| 1 | 5 | 1 | `backward` | 24.188448 | 23.674..24.961 | 25.019095 | 24.562..25.962 | 0.830648 | 3.434069% | `PASS` |
| 1 | 5 | 1 | `optimizer` | 2.543617 | 2.531..2.553 | 2.544300 | 2.534..2.553 | 0.000683 | 0.026852% | `PASS` |
| 1 | 6 | 1 | `total` | 52.365273 | 51.400..53.464 | 52.653487 | 51.581..53.488 | 0.288215 | 0.550393% | `PASS` |
| 1 | 6 | 1 | `forward` | 24.572252 | 24.248..24.888 | 24.649321 | 24.249..24.917 | 0.077069 | 0.313642% | `PASS` |
| 1 | 6 | 1 | `backward` | 25.265653 | 24.606..26.043 | 25.454518 | 24.784..26.018 | 0.188866 | 0.747521% | `PASS` |
| 1 | 6 | 1 | `optimizer` | 2.537106 | 2.533..2.547 | 2.547282 | 2.540..2.554 | 0.010176 | 0.401087% | `PASS` |
| 1 | 7 | 1 | `total` | 50.948765 | 50.433..52.426 | 52.583089 | 51.547..53.470 | 1.634324 | 3.207778% | `PASS` |
| 1 | 7 | 1 | `forward` | 23.990066 | 23.711..24.474 | 24.603595 | 24.235..24.909 | 0.613529 | 2.557431% | `PASS` |
| 1 | 7 | 1 | `backward` | 24.422878 | 24.179..25.409 | 25.427747 | 24.772..26.007 | 1.004869 | 4.114458% | `PASS` |
| 1 | 7 | 1 | `optimizer` | 2.540691 | 2.527..2.545 | 2.548240 | 2.539..2.554 | 0.007549 | 0.297124% | `PASS` |
| 2 | 0 | 0 | `total` | 52.426516 | 51.469..53.158 | 54.173894 | 53.231..55.023 | 1.747378 | 3.333004% | `PASS` |
| 2 | 0 | 0 | `forward` | 24.430242 | 24.052..24.763 | 24.493107 | 24.154..24.766 | 0.062865 | 0.257322% | `PASS` |
| 2 | 0 | 0 | `backward` | 25.534537 | 24.872..26.130 | 27.129894 | 26.541..27.716 | 1.595357 | 6.247842% | `FAIL` |
| 2 | 0 | 0 | `optimizer` | 2.538295 | 2.531..2.558 | 2.541376 | 2.532..2.548 | 0.003081 | 0.121381% | `PASS` |
| 2 | 1 | 0 | `total` | 51.574804 | 50.886..53.563 | 54.290329 | 53.392..55.181 | 2.715526 | 5.265218% | `FAIL` |
| 2 | 1 | 0 | `forward` | 24.031092 | 23.755..24.520 | 24.546975 | 24.221..24.863 | 0.515883 | 2.146731% | `PASS` |
| 2 | 1 | 0 | `backward` | 24.993235 | 24.592..26.509 | 27.201131 | 26.632..27.781 | 2.207897 | 8.833976% | `FAIL` |
| 2 | 1 | 0 | `optimizer` | 2.535602 | 2.530..2.544 | 2.538131 | 2.533..2.549 | 0.002528 | 0.099700% | `PASS` |
| 2 | 2 | 0 | `total` | 53.711582 | 53.056..54.473 | 53.431832 | 52.736..54.295 | 0.279751 | 0.520839% | `PASS` |
| 2 | 2 | 0 | `forward` | 24.479074 | 24.272..24.714 | 24.199958 | 23.964..24.507 | 0.279117 | 1.140227% | `PASS` |
| 2 | 2 | 0 | `backward` | 26.697513 | 26.236..27.224 | 26.693427 | 26.228..27.251 | 0.004086 | 0.015307% | `PASS` |
| 2 | 2 | 0 | `optimizer` | 2.542699 | 2.535..2.551 | 2.537200 | 2.532..2.545 | 0.005498 | 0.216227% | `PASS` |
| 2 | 3 | 0 | `total` | 50.926792 | 50.197..51.705 | 53.762294 | 53.033..54.577 | 2.835502 | 5.567800% | `FAIL` |
| 2 | 3 | 0 | `forward` | 23.462688 | 23.205..24.120 | 24.328190 | 24.072..24.616 | 0.865503 | 3.688849% | `PASS` |
| 2 | 3 | 0 | `backward` | 24.904311 | 24.447..25.146 | 26.906129 | 26.437..27.432 | 2.001818 | 8.038040% | `FAIL` |
| 2 | 3 | 0 | `optimizer` | 2.538481 | 2.524..2.546 | 2.539852 | 2.524..2.550 | 0.001371 | 0.054028% | `PASS` |
| 2 | 4 | 1 | `total` | 51.079774 | 50.213..52.157 | 52.152644 | 51.438..53.573 | 1.072871 | 2.100382% | `PASS` |
| 2 | 4 | 1 | `forward` | 24.281031 | 23.930..24.750 | 24.454715 | 24.174..24.942 | 0.173684 | 0.715305% | `PASS` |
| 2 | 4 | 1 | `backward` | 24.205990 | 23.596..24.873 | 25.156493 | 24.720..26.095 | 0.950502 | 3.926724% | `PASS` |
| 2 | 4 | 1 | `optimizer` | 2.538381 | 2.534..2.547 | 2.548458 | 2.540..2.555 | 0.010077 | 0.397005% | `PASS` |
| 2 | 5 | 1 | `total` | 50.448660 | 49.747..51.592 | 51.898134 | 51.145..53.332 | 1.449474 | 2.873167% | `PASS` |
| 2 | 5 | 1 | `forward` | 23.943171 | 23.637..24.512 | 24.330897 | 24.054..24.819 | 0.387727 | 1.619364% | `PASS` |
| 2 | 5 | 1 | `backward` | 23.960082 | 23.564..24.619 | 25.018679 | 24.544..25.971 | 1.058597 | 4.418171% | `PASS` |
| 2 | 5 | 1 | `optimizer` | 2.544618 | 2.534..2.556 | 2.546096 | 2.542..2.552 | 0.001478 | 0.058083% | `PASS` |
| 2 | 6 | 1 | `total` | 52.311276 | 51.539..53.215 | 52.645345 | 51.621..53.482 | 0.334069 | 0.638618% | `PASS` |
| 2 | 6 | 1 | `forward` | 24.618925 | 24.291..24.814 | 24.641741 | 24.275..24.910 | 0.022816 | 0.092677% | `PASS` |
| 2 | 6 | 1 | `backward` | 25.158226 | 24.714..26.033 | 25.455889 | 24.797..26.025 | 0.297663 | 1.183162% | `PASS` |
| 2 | 6 | 1 | `optimizer` | 2.540259 | 2.531..2.550 | 2.547382 | 2.541..2.553 | 0.007123 | 0.280424% | `PASS` |
| 2 | 7 | 1 | `total` | 51.315243 | 50.620..52.236 | 52.610374 | 51.566..53.497 | 1.295131 | 2.523871% | `PASS` |
| 2 | 7 | 1 | `forward` | 24.147911 | 23.903..24.732 | 24.588288 | 24.226..24.884 | 0.440377 | 1.823665% | `PASS` |
| 2 | 7 | 1 | `backward` | 24.620532 | 24.124..24.966 | 25.479710 | 24.795..26.067 | 0.859177 | 3.489679% | `PASS` |
| 2 | 7 | 1 | `optimizer` | 2.540266 | 2.530..2.551 | 2.545861 | 2.542..2.553 | 0.005596 | 0.220272% | `PASS` |

### `tensor_parallel` 3-repetition descriptive compute summaries (`32` rank × phase rows, `descriptive_only=True`)

| Rank | Phase | Native 3-Rep Med (ms) | Native Min..Max (Range) | Fake 3-Rep Med (ms) | Fake Min..Max (Range) | Abs Error (ms) | Rel Error (%) | Verdict |
| ---: | --- | ---: | --- | ---: | --- | ---: | ---: | --- |
| 0 | `backward` | 26.316039 | 25.535..26.450 (0.915) | 27.129894 | 27.129..27.178 (0.049) | 0.813855 | 3.092622% | `PASS` |
| 0 | `forward` | 24.575699 | 24.430..24.642 (0.212) | 24.493107 | 24.479..24.587 (0.108) | 0.082592 | 0.336072% | `PASS` |
| 0 | `optimizer` | 2.538295 | 2.537..2.544 (0.007) | 2.541376 | 2.537..2.543 (0.005) | 0.003081 | 0.121381% | `PASS` |
| 0 | `total` | 53.534887 | 52.427..53.677 (1.250) | 54.173894 | 54.128..54.297 (0.168) | 0.639007 | 1.193626% | `PASS` |
| 1 | `backward` | 24.993235 | 24.971..25.505 (0.534) | 27.201131 | 27.190..27.242 (0.053) | 2.207897 | 8.833976% | `FAIL` |
| 1 | `forward` | 23.786654 | 23.510..24.031 (0.521) | 24.551556 | 24.547..24.568 (0.021) | 0.764902 | 3.215677% | `PASS` |
| 1 | `optimizer` | 2.539192 | 2.536..2.540 (0.004) | 2.538496 | 2.538..2.543 (0.005) | 0.000696 | 0.027410% | `PASS` |
| 1 | `total` | 51.574804 | 51.066..51.927 (0.860) | 54.290329 | 54.285..54.348 (0.063) | 2.715526 | 5.265218% | `FAIL` |
| 2 | `backward` | 25.907089 | 24.771..26.698 (1.927) | 26.809099 | 26.693..26.811 (0.117) | 0.902010 | 3.481711% | `PASS` |
| 2 | `forward` | 24.386238 | 24.152..24.479 (0.327) | 24.316970 | 24.200..24.334 (0.134) | 0.069268 | 0.284045% | `PASS` |
| 2 | `optimizer` | 2.542859 | 2.543..2.544 (0.001) | 2.539934 | 2.537..2.544 (0.007) | 0.002925 | 0.115008% | `PASS` |
| 2 | `total` | 52.832469 | 51.453..53.712 (2.258) | 53.662901 | 53.432..53.690 (0.258) | 0.830433 | 1.571822% | `PASS` |
| 3 | `backward` | 24.904311 | 24.810..25.941 (1.130) | 26.906129 | 26.863..26.982 (0.119) | 2.001818 | 8.038040% | `FAIL` |
| 3 | `forward` | 23.767158 | 23.463..24.070 (0.607) | 24.328190 | 24.327..24.422 (0.095) | 0.561032 | 2.360537% | `PASS` |
| 3 | `optimizer` | 2.538481 | 2.537..2.541 (0.004) | 2.540398 | 2.540..2.541 (0.001) | 0.001917 | 0.075518% | `PASS` |
| 3 | `total` | 51.160234 | 50.927..52.661 (1.734) | 53.762294 | 53.741..53.949 (0.207) | 2.602060 | 5.086099% | `FAIL` |
| 4 | `backward` | 24.259087 | 24.206..24.343 (0.137) | 25.156493 | 25.146..25.172 (0.026) | 0.897406 | 3.699257% | `PASS` |
| 4 | `forward` | 24.288117 | 24.281..24.342 (0.061) | 24.456817 | 24.455..24.467 (0.013) | 0.168701 | 0.694582% | `PASS` |
| 4 | `optimizer` | 2.540285 | 2.538..2.546 (0.008) | 2.548369 | 2.547..2.548 (0.002) | 0.008084 | 0.318232% | `PASS` |
| 4 | `total` | 51.079774 | 51.076..51.249 (0.173) | 52.162332 | 52.153..52.174 (0.022) | 1.082558 | 2.119349% | `PASS` |
| 5 | `backward` | 24.188448 | 23.960..24.280 (0.320) | 25.018679 | 25.010..25.019 (0.009) | 0.830232 | 3.432349% | `PASS` |
| 5 | `forward` | 23.943619 | 23.943..24.031 (0.088) | 24.307818 | 24.298..24.331 (0.032) | 0.364199 | 1.521069% | `PASS` |
| 5 | `optimizer` | 2.543617 | 2.539..2.545 (0.005) | 2.546096 | 2.544..2.549 (0.005) | 0.002479 | 0.097460% | `PASS` |
| 5 | `total` | 50.727142 | 50.449..50.887 (0.439) | 51.869107 | 51.853..51.898 (0.045) | 1.141965 | 2.251192% | `PASS` |
| 6 | `backward` | 25.158226 | 24.393..25.266 (0.873) | 25.454518 | 25.446..25.456 (0.010) | 0.296292 | 1.177716% | `PASS` |
| 6 | `forward` | 24.572252 | 24.363..24.619 (0.256) | 24.641741 | 24.621..24.649 (0.029) | 0.069489 | 0.282797% | `PASS` |
| 6 | `optimizer` | 2.540259 | 2.537..2.546 (0.009) | 2.547382 | 2.547..2.548 (0.001) | 0.007123 | 0.280424% | `PASS` |
| 6 | `total` | 52.311276 | 51.300..52.365 (1.065) | 52.645345 | 52.617..52.653 (0.036) | 0.334069 | 0.638618% | `PASS` |
| 7 | `backward` | 24.620532 | 24.423..25.296 (0.873) | 25.448439 | 25.428..25.480 (0.052) | 0.827906 | 3.362665% | `PASS` |
| 7 | `forward` | 24.147911 | 23.990..24.475 (0.485) | 24.603595 | 24.588..24.607 (0.018) | 0.455684 | 1.887056% | `PASS` |
| 7 | `optimizer` | 2.540266 | 2.538..2.541 (0.003) | 2.545861 | 2.545..2.548 (0.003) | 0.005596 | 0.220272% | `PASS` |
| 7 | `total` | 51.315243 | 50.949..52.338 (1.389) | 52.597147 | 52.583..52.610 (0.027) | 1.281904 | 2.498096% | `PASS` |

## Multi-stream `nvjet_sm90` peer-wait overlap and unblocked-rank boundary (Decision A1)

In `8`-rank coupled native training, ranks reaching blocking MoE `ncclAllToAll` / P2P `ncclRecv` waits early block `Stream 7` while the host queues `TEGroupedMLP` `grouped_gemm` `nvjet_sm90` kernels across `4` concurrent CUDA GEMM streams. On Fake (`FakeProcessGroup`, `1` H800), peer waits are absent, so `gpu_activity_ms == active_ms` (`ov = 0.000 ms`) on every rank, repetition, and phase:

### `expert_replicas`: backward `active_ms` vs `gpu_activity_ms` and peer-wait overlap `ov` (`24` rep × rank cells)

| Rep | Rank | Stage | Native `active_ms` | Native `gpu_activity_ms` | Native `ov = gpu - act` (ms) | Fake `active_ms` (`ov=0.000`) | `active_ms` Rel Err | `gpu_activity_ms` Rel Err | Primary Verdict |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0 | 32.120 | 34.019 | 1.899 | 32.874 | +2.350% | -3.364% | `PASS` |
| 0 | 1 | 0 | 30.822 | 34.877 | 4.055 | 32.457 | +5.304% | -6.939% | `FAIL` |
| 0 | 2 | 0 | 31.549 | 34.858 | 3.309 | 32.863 | +4.163% | -5.725% | `PASS` |
| 0 | 3 | 0 | 31.792 | 33.900 | 2.108 | 32.383 | +1.857% | -4.477% | `PASS` |
| 0 | 4 | 1 | 30.306 | 31.512 | 1.206 | 30.611 | +1.007% | -2.858% | `PASS` |
| 0 | 5 | 1 | 29.862 | 31.117 | 1.255 | 30.429 | +1.897% | -2.214% | `PASS` |
| 0 | 6 | 1 | 30.207 | 31.652 | 1.444 | 30.788 | +1.921% | -2.730% | `PASS` |
| 0 | 7 | 1 | 29.599 | 32.171 | 2.573 | 30.458 | +2.902% | -5.326% | `PASS` |
| 1 | 0 | 0 | 32.233 | 33.497 | 1.264 | 32.854 | +1.927% | -1.919% | `PASS` |
| 1 | 1 | 0 | 30.504 | 34.743 | 4.239 | 32.485 | +6.494% | -6.499% | `FAIL` |
| 1 | 2 | 0 | 32.148 | 33.255 | 1.106 | 32.850 | +2.181% | -1.218% | `PASS` |
| 1 | 3 | 0 | 30.123 | 35.970 | 5.847 | 32.425 | +7.643% | -9.855% | `FAIL` |
| 1 | 4 | 1 | 30.226 | 31.128 | 0.903 | 30.615 | +1.288% | -1.649% | `PASS` |
| 1 | 5 | 1 | 29.461 | 32.601 | 3.140 | 30.409 | +3.217% | -6.724% | `PASS` |
| 1 | 6 | 1 | 30.482 | 31.311 | 0.829 | 30.772 | +0.951% | -1.723% | `PASS` |
| 1 | 7 | 1 | 29.794 | 31.240 | 1.446 | 30.557 | +2.562% | -2.187% | `PASS` |
| 2 | 0 | 0 | 32.614 | 32.779 | 0.164 | 32.824 | +0.643% | +0.139% | `PASS` |
| 2 | 1 | 0 | 29.487 | 37.418 | 7.931 | 32.481 | +10.154% | -13.194% | `FAIL` |
| 2 | 2 | 0 | 30.476 | 37.010 | 6.535 | 32.818 | +7.686% | -11.327% | `FAIL` |
| 2 | 3 | 0 | 32.246 | 32.729 | 0.483 | 32.316 | +0.217% | -1.263% | `PASS` |
| 2 | 4 | 1 | 29.970 | 31.952 | 1.981 | 30.598 | +2.093% | -4.238% | `PASS` |
| 2 | 5 | 1 | 30.057 | 31.238 | 1.181 | 30.415 | +1.188% | -2.636% | `PASS` |
| 2 | 6 | 1 | 29.835 | 32.178 | 2.343 | 30.761 | +3.103% | -4.404% | `PASS` |
| 2 | 7 | 1 | 30.193 | 31.282 | 1.089 | 30.519 | +1.079% | -2.438% | `PASS` |

### `tensor_parallel`: backward `active_ms` vs `gpu_activity_ms` and peer-wait overlap `ov` (`24` rep × rank cells)

| Rep | Rank | Stage | Native `active_ms` | Native `gpu_activity_ms` | Native `ov = gpu - act` (ms) | Fake `active_ms` (`ov=0.000`) | `active_ms` Rel Err | `gpu_activity_ms` Rel Err | Primary Verdict |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 0 | 0 | 26.316 | 29.327 | 3.011 | 27.129 | +3.089% | -7.496% | `PASS` |
| 0 | 1 | 0 | 24.971 | 32.129 | 7.158 | 27.242 | +9.096% | -15.209% | `FAIL` |
| 0 | 2 | 0 | 24.771 | 31.811 | 7.040 | 26.809 | +8.230% | -15.723% | `FAIL` |
| 0 | 3 | 0 | 25.941 | 28.901 | 2.960 | 26.982 | +4.014% | -6.640% | `PASS` |
| 0 | 4 | 1 | 24.259 | 27.921 | 3.662 | 25.172 | +3.761% | -9.848% | `PASS` |
| 0 | 5 | 1 | 24.280 | 27.866 | 3.586 | 25.010 | +3.004% | -10.251% | `PASS` |
| 0 | 6 | 1 | 24.393 | 29.002 | 4.609 | 25.446 | +4.319% | -12.259% | `PASS` |
| 0 | 7 | 1 | 25.296 | 26.157 | 0.862 | 25.448 | +0.604% | -2.710% | `PASS` |
| 1 | 0 | 0 | 26.450 | 29.411 | 2.962 | 27.178 | +2.753% | -7.594% | `PASS` |
| 1 | 1 | 0 | 25.505 | 30.925 | 5.420 | 27.190 | +6.604% | -12.079% | `FAIL` |
| 1 | 2 | 0 | 25.907 | 29.197 | 3.290 | 26.811 | +3.488% | -8.173% | `PASS` |
| 1 | 3 | 0 | 24.810 | 31.816 | 7.006 | 26.863 | +8.275% | -15.566% | `FAIL` |
| 1 | 4 | 1 | 24.343 | 27.202 | 2.859 | 25.146 | +3.298% | -7.557% | `PASS` |
| 1 | 5 | 1 | 24.188 | 28.259 | 4.071 | 25.019 | +3.434% | -11.466% | `PASS` |
| 1 | 6 | 1 | 25.266 | 25.955 | 0.689 | 25.455 | +0.748% | -1.928% | `PASS` |
| 1 | 7 | 1 | 24.423 | 28.735 | 4.312 | 25.428 | +4.114% | -11.510% | `PASS` |
| 2 | 0 | 0 | 25.535 | 31.111 | 5.576 | 27.130 | +6.248% | -12.797% | `FAIL` |
| 2 | 1 | 0 | 24.993 | 31.915 | 6.921 | 27.201 | +8.834% | -14.769% | `FAIL` |
| 2 | 2 | 0 | 26.698 | 27.245 | 0.548 | 26.693 | -0.015% | -2.026% | `PASS` |
| 2 | 3 | 0 | 24.904 | 31.716 | 6.812 | 26.906 | +8.038% | -15.165% | `FAIL` |
| 2 | 4 | 1 | 24.206 | 27.915 | 3.709 | 25.156 | +3.927% | -9.881% | `PASS` |
| 2 | 5 | 1 | 23.960 | 28.616 | 4.656 | 25.019 | +4.418% | -12.570% | `PASS` |
| 2 | 6 | 1 | 25.158 | 26.070 | 0.911 | 25.456 | +1.183% | -2.355% | `PASS` |
| 2 | 7 | 1 | 24.621 | 28.833 | 4.212 | 25.480 | +3.490% | -11.630% | `PASS` |

- **Physical proof on both cases:** Across all `48` Stage-1 cells (`48/48 PASS`) and every Stage-0 cell with small peer-wait overlap (`ov < 1.0 ms`, e.g., `expert rep 2 rank 0` `ov=0.164 ms -> +0.643%`, `rep 2 rank 3` `ov=0.483 ms -> +0.217%`; `tp rep 2 rank 2` `ov=0.548 ms -> -0.015%`), Fake matches Native within **`<= 4.418%`** (Stage 0 unblocked **`<= 0.643%`**). Conversely, **every single** `active_ms > +5%` cell (`19/192` across both cases) occurs exclusively where Native backward `ov` reaches **`4.055–7.931 ms`** (`expert`: `4.055–7.931 ms`; `tp`: `5.420–7.158 ms`), confirming the `1`-GPU `FakeProcessGroup` zero-wait physical boundary (`max active_ms` `10.154%` on `expert rep 2 rank 1` at `ov = 7.931 ms`, where `4`-stream SM-contending `nvjet_sm90` kernels inflate Native `gpu_activity_ms` to `37.418 ms`, `-13.194%` vs Fake `32.481 ms`).

## Two-way backward breakdown (`dp`/`tp`/`ep`/`reduce_scatter` breakout & pre-fix vs `v3` comparison)

Observed per-measured-step collective operation breakdown from `event_on` `rank{0,4}.txt` traces and NVTX provenance:

- **`expert_replicas` (`TP=1, PP=2, DP=4, EP=2`):**
  - `dp_allreduce` (`dp` group inside `dp_allreduce` CMD): **`2` calls/step** (`1` main DP bucket + `1` `expert_parallel_buffers` DP bucket).
  - `tp_allreduce` (`tp` group `all_reduce`): **`0`** inside backward (`24` calls/step inside `forward_step` only on Stage-1 ranks `4..7` for `VocabParallelCrossEntropy`; `0` on Stage 0).
  - `ep_allreduce`: **`0`** (`EP` communication uses `144` `all_to_all_single` in `forward_step` + `144` in `backward_step`, plus `48` `all_gather_into_tensor` in `forward_step`).
  - `torch.distributed.reduce_scatter`: **`0`** (`364` Stage-0 / `388` Stage-1 total comm sub-ops/step).
- **`tensor_parallel` (`TP=2, PP=2, DP=2, EP=2`):**
  - `dp_allreduce` (`dp_allreduce` CMD): **`2` `dp` `all_reduce` + `1` `tp` `all_reduce` (non-TP parameter finalization) = `3` calls/step**.
  - `tp_allreduce`: **`1`** call/step inside `dp_allreduce` (Stage 0 & Stage 1) + **`24`** calls/step inside `forward_step` on Stage 1; **`0`** inside `backward_step`.
  - `ep_allreduce`: **`0`** (`144` fwd + `144` bwd `all_to_all_single` + `48` `all_gather_into_tensor`).
  - `torch.distributed.reduce_scatter` (`comm_func=reducescatter`, `tp` group): **`144` calls/step** (`48` in `forward_step` + `96` in `backward_step`), plus `reduce_scatter_tensor` (`104`/step: `56` fwd + `48` bwd on Stage 0; `48` fwd + `56` bwd on Stage 1), `all_gather` (`144`/step), and `all_gather_into_tensor` (`200` Stage 0 / `208` Stage 1) -> `909` Stage-0 / `933` Stage-1 comm sub-ops/step.

Comparison across pre-fix `det` (`20261120qwennativedet`, prior to `ee7f180` + local `$TMPDIR`), post-fix JuiceFS `det_v2` (`ee7f180` on `20261120qwennativedet`), and formal `v3` (`20261120qwennativedet_local` with worker-local `$TMPDIR`; identical to `0.000000 ms` against `nativeq6_{expert,tp}_det_v3`):

### `expert_replicas` two-way backward & communication table (`24` rep × rank rows)

| Rep | Rank | Formal `v3` Native BW (ms) | Fake BW (ms) | Formal BW Rel Err | Native `v3` Comm Union (ms) | Post-Fix JuiceFS `det_v2` Native BW (ms) | Pre-Fix `det` Native BW (ms) | Pre-Fix `det` Comm Union (ms) |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 32.120 | 32.874 | 2.350% (`PASS`) | 405.689 | 32.621 | 32.621 | 329.905 |
| 0 | 1 | 30.822 | 32.457 | 5.304% (`FAIL`) | 513.461 | 29.779 | 29.779 | 785.847 |
| 0 | 2 | 31.549 | 32.863 | 4.163% (`PASS`) | 416.161 | 32.055 | 32.055 | 434.385 |
| 0 | 3 | 31.792 | 32.383 | 1.857% (`PASS`) | 274.812 | 30.428 | 30.428 | 694.147 |
| 0 | 4 | 30.306 | 30.611 | 1.007% (`PASS`) | 307.311 | 30.595 | 30.595 | 277.815 |
| 0 | 5 | 29.862 | 30.429 | 1.897% (`PASS`) | 435.344 | 28.968 | 28.968 | 654.840 |
| 0 | 6 | 30.207 | 30.788 | 1.921% (`PASS`) | 374.206 | 30.410 | 30.410 | 334.180 |
| 0 | 7 | 29.599 | 30.458 | 2.902% (`PASS`) | 448.244 | 29.481 | 29.481 | 619.285 |
| 1 | 0 | 32.233 | 32.854 | 1.927% (`PASS`) | 344.172 | 30.878 | 30.878 | 590.179 |
| 1 | 1 | 30.504 | 32.485 | 6.494% (`FAIL`) | 479.093 | 31.723 | 31.723 | 514.475 |
| 1 | 2 | 32.148 | 32.850 | 2.181% (`PASS`) | 276.890 | 30.691 | 30.691 | 491.836 |
| 1 | 3 | 30.123 | 32.425 | 7.643% (`FAIL`) | 651.721 | 31.414 | 31.414 | 450.420 |
| 1 | 4 | 30.226 | 30.615 | 1.288% (`PASS`) | 325.995 | 29.282 | 29.282 | 620.176 |
| 1 | 5 | 29.461 | 30.409 | 3.217% (`PASS`) | 509.417 | 30.040 | 30.040 | 340.869 |
| 1 | 6 | 30.482 | 30.772 | 0.951% (`PASS`) | 305.495 | 29.654 | 29.654 | 499.110 |
| 1 | 7 | 29.794 | 30.557 | 2.562% (`PASS`) | 372.642 | 30.036 | 30.036 | 439.768 |
| 2 | 0 | 32.614 | 32.824 | 0.643% (`PASS`) | 152.998 | 32.156 | 32.156 | 275.691 |
| 2 | 1 | 29.487 | 32.481 | 10.154% (`FAIL`) | 741.976 | 31.074 | 31.074 | 530.004 |
| 2 | 2 | 30.476 | 32.818 | 7.686% (`FAIL`) | 550.796 | 31.981 | 31.981 | 476.721 |
| 2 | 3 | 32.246 | 32.316 | 0.217% (`PASS`) | 229.031 | 31.366 | 31.366 | 489.662 |
| 2 | 4 | 29.970 | 30.598 | 2.093% (`PASS`) | 384.212 | 30.333 | 30.333 | 377.407 |
| 2 | 5 | 30.057 | 30.415 | 1.188% (`PASS`) | 324.586 | 30.034 | 30.034 | 444.395 |
| 2 | 6 | 29.835 | 30.761 | 3.103% (`PASS`) | 400.821 | 30.206 | 30.206 | 338.718 |
| 2 | 7 | 30.193 | 30.519 | 1.079% (`PASS`) | 297.694 | 29.916 | 29.916 | 510.459 |

### `tensor_parallel` two-way backward & communication table (`24` rep × rank rows)

| Rep | Rank | Formal `v3` Native BW (ms) | Fake BW (ms) | Formal BW Rel Err | Native `v3` Comm Union (ms) | Post-Fix JuiceFS `det_v2` Native BW (ms) | Pre-Fix `det` Native BW (ms) | Pre-Fix `det` Comm Union (ms) |
| ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0 | 0 | 26.316 | 27.129 | 3.089% (`PASS`) | 393.681 | 25.701 | 31.228 | 682.267 |
| 0 | 1 | 24.971 | 27.242 | 9.096% (`FAIL`) | 1121.116 | 25.147 | 101.682 | 952.986 |
| 0 | 2 | 24.771 | 26.809 | 8.230% (`FAIL`) | 952.707 | 26.297 | 31.363 | 459.609 |
| 0 | 3 | 25.941 | 26.982 | 4.014% (`PASS`) | 729.315 | 24.966 | 167.140 | 907.193 |
| 0 | 4 | 24.259 | 25.172 | 3.761% (`PASS`) | 716.250 | 23.912 | 26.878 | 958.350 |
| 0 | 5 | 24.280 | 25.010 | 3.004% (`PASS`) | 843.280 | 23.989 | 30.466 | 1007.312 |
| 0 | 6 | 24.393 | 25.446 | 4.319% (`PASS`) | 856.799 | 25.402 | 29.228 | 315.631 |
| 0 | 7 | 25.296 | 25.448 | 0.604% (`PASS`) | 465.208 | 24.424 | 214.098 | 929.303 |
| 1 | 0 | 26.450 | 27.178 | 2.753% (`PASS`) | 635.916 | 26.060 | 40.639 | 492.102 |
| 1 | 1 | 25.505 | 27.190 | 6.604% (`FAIL`) | 1018.235 | 25.495 | 113.888 | 859.259 |
| 1 | 2 | 25.907 | 26.811 | 3.488% (`PASS`) | 584.270 | 25.797 | 38.204 | 467.080 |
| 1 | 3 | 24.810 | 26.863 | 8.275% (`FAIL`) | 1131.693 | 25.436 | 103.915 | 684.044 |
| 1 | 4 | 24.343 | 25.146 | 3.298% (`PASS`) | 768.860 | 24.483 | 48.588 | 612.464 |
| 1 | 5 | 24.188 | 25.019 | 3.434% (`PASS`) | 979.606 | 24.429 | 52.391 | 740.556 |
| 1 | 6 | 25.266 | 25.455 | 0.748% (`PASS`) | 522.419 | 25.321 | 26.713 | 274.754 |
| 1 | 7 | 24.423 | 25.428 | 4.114% (`PASS`) | 1079.236 | 24.417 | 162.875 | 798.118 |
| 2 | 0 | 25.535 | 27.130 | 6.248% (`FAIL`) | 915.805 | 25.456 | 88.355 | 745.440 |
| 2 | 1 | 24.993 | 27.201 | 8.834% (`FAIL`) | 1010.396 | 25.790 | 51.568 | 775.984 |
| 2 | 2 | 26.698 | 26.693 | 0.015% (`PASS`) | 381.199 | 25.710 | 35.944 | 579.717 |
| 2 | 3 | 24.904 | 26.906 | 8.038% (`FAIL`) | 1257.217 | 25.097 | 133.800 | 887.364 |
| 2 | 4 | 24.206 | 25.156 | 3.927% (`PASS`) | 817.170 | 24.446 | 41.878 | 671.949 |
| 2 | 5 | 23.960 | 25.019 | 4.418% (`PASS`) | 1023.880 | 24.298 | 60.211 | 810.020 |
| 2 | 6 | 25.158 | 25.456 | 1.183% (`PASS`) | 405.836 | 25.069 | 32.926 | 409.937 |
| 2 | 7 | 24.621 | 25.480 | 3.490% (`PASS`) | 1055.161 | 24.562 | 159.998 | 723.361 |

In `tensor_parallel`, fixing `torch.distributed.reduce_scatter` scoping (`ee7f180`, `det` -> `det_v2`) eliminates the `~188 ms` compute inflation (`det` Native BW up to `214.098 ms`), moving those `144` `reduce_scatter` calls/step cleanly into `communication`, while moving Native `nsys` flushing off JuiceFS onto worker-local `$TMPDIR` (`det_v2` -> `v3`) restores unperturbed backward execution (`23.960–26.698 ms`).

## Explanatory compute controls (`diagnostic_only=True`)

| Case | Comparison | Phase | Cells `<= 5%` | Actual (`min..max` ms) | Predicted (`min..max` ms) | Rel Error (`min..max`%) |
| --- | --- | --- | ---: | --- | --- | --- |
| `expert_replicas` | `CMD toggle: on_nvtx vs nvtx` | `total` | 24/24 | 60.450..61.875 | 60.491..61.879 | 0.001%..0.109% |
| `expert_replicas` | `CMD toggle: on_nvtx vs nvtx` | `forward` | 24/24 | 23.931..25.540 | 23.906..25.564 | 0.004%..0.162% |
| `expert_replicas` | `CMD toggle: on_nvtx vs nvtx` | `backward` | 24/24 | 30.437..32.880 | 30.409..32.874 | 0.001%..0.199% |
| `expert_replicas` | `CMD toggle: on_nvtx vs nvtx` | `optimizer` | 24/24 | 4.685..4.702 | 4.684..4.702 | 0.000%..0.166% |
| `expert_replicas` | `Unprofiled CMD event vs on_nvtx active` | `total` | 0/24 | 60.491..61.879 | 571.135..665.545 | 840.944%..989.110% |
| `expert_replicas` | `Unprofiled CMD event vs on_nvtx active` | `forward` | 0/24 | 23.906..25.564 | 330.580..370.345 | 1199.343%..1441.195% |
| `expert_replicas` | `Unprofiled CMD event vs on_nvtx active` | `backward` | 0/24 | 30.409..32.874 | 234.145..287.330 | 665.929%..787.296% |
| `expert_replicas` | `Unprofiled CMD event vs on_nvtx active` | `optimizer` | 0/24 | 4.684..4.702 | 7.540..8.855 | 60.573%..88.341% |
| `tensor_parallel` | `CMD toggle: on_nvtx vs nvtx` | `total` | 24/24 | 51.872..54.322 | 51.853..54.348 | 0.009%..0.341% |
| `tensor_parallel` | `CMD toggle: on_nvtx vs nvtx` | `forward` | 24/24 | 24.213..24.655 | 24.200..24.649 | 0.000%..0.361% |
| `tensor_parallel` | `CMD toggle: on_nvtx vs nvtx` | `backward` | 24/24 | 25.015..27.203 | 25.010..27.242 | 0.002%..0.273% |
| `tensor_parallel` | `CMD toggle: on_nvtx vs nvtx` | `optimizer` | 24/24 | 2.535..2.549 | 2.537..2.549 | 0.002%..0.203% |
| `tensor_parallel` | `Unprofiled CMD event vs on_nvtx active` | `total` | 0/24 | 51.853..54.348 | 731.465..800.180 | 1250.217%..1391.478% |
| `tensor_parallel` | `Unprofiled CMD event vs on_nvtx active` | `forward` | 0/24 | 24.200..24.649 | 408.450..449.065 | 1567.612%..1738.766% |
| `tensor_parallel` | `Unprofiled CMD event vs on_nvtx active` | `backward` | 0/24 | 25.010..27.242 | 316.185..339.645 | 1065.449%..1219.864% |
| `tensor_parallel` | `Unprofiled CMD event vs on_nvtx active` | `optimizer` | 0/24 | 2.537..2.549 | 6.685..7.085 | 163.148%..178.814% |

`CMD toggle: on_nvtx vs nvtx` agrees within `<= 0.361%` across all `192/192` cells (`96/96` per case), proving `CMD` event recording leaves GPU-active compute unchanged. Conversely, `Unprofiled CMD event` duration in `on` (`event_on`) inflates over GPU-active compute by **`+840.94%..+989.11%`** on `expert_replicas` (`571.13–665.54 ms` vs `60.49–61.88 ms`) and **`+1250.22%..+1391.48%`** on `tensor_parallel` (`731.47–800.18 ms` vs `51.85–54.35 ms`) because Qwen3 MoE's `forward_step`/`backward_step` `CMD` CUDA events wrap synchronous Python dispatch & per-collective hook intervals across `364–933` sub-ops/step.

## Step simulation results (`<= 10.00%`)

### Repetition summary & 3-repetition descriptive medians (`event_on` formal vs diagnostic `event_on_nvtx`)

| Case | Mode | Rep | Native `off` Actual (ms) | Actual Min..Max (ms) | Predicted Step (ms) | Pred Min..Max (ms) | Abs Error (ms) | Rel Error (%) | Samples `>10%` | Verdict |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| `expert_replicas` | `event_on` | 0 | 665.728 | 655.435..700.166 | 779.950 | 741.970..1299.530 | 114.222 | 17.158% | 10/10 | `FAIL` |
| `expert_replicas` | `event_on` | 1 | 779.612 | 676.718..822.909 | 774.120 | 752.510..809.150 | 5.492 | 0.704% | 1/10 | `PASS` |
| `expert_replicas` | `event_on` | 2 | 731.541 | 695.669..777.734 | 765.085 | 738.680..817.550 | 33.544 | 4.585% | 1/10 | `PASS` |
| `expert_replicas` | `event_on_nvtx` | 0 | 665.728 | 655.435..700.166 | 1152.475 | 1119.400..1191.200 | 486.747 | 73.115% | 10/10 | `FAIL` |
| `expert_replicas` | `event_on_nvtx` | 1 | 779.612 | 676.718..822.909 | 1172.215 | 1145.890..1549.080 | 392.603 | 50.359% | 10/10 | `FAIL` |
| `expert_replicas` | `event_on_nvtx` | 2 | 731.541 | 695.669..777.734 | 1191.855 | 1165.230..1300.910 | 460.314 | 62.924% | 10/10 | `FAIL` |
| `expert_replicas` | `event_on` (3-rep med, `descriptive_only=True`) | 0..2 | 731.541 | 665.728..779.612 | 774.120 | 765.085..779.950 | 42.579 | 5.820% | — | `PASS` |
| `expert_replicas` | `event_on_nvtx` (3-rep med, `descriptive_only=True`) | 0..2 | 731.541 | 665.728..779.612 | 1172.215 | 1152.475..1191.855 | 440.674 | 60.239% | — | `FAIL` |
| `tensor_parallel` | `event_on` | 0 | 841.498 | 820.430..857.337 | 965.215 | 950.130..1051.260 | 123.717 | 14.702% | 10/10 | `FAIL` |
| `tensor_parallel` | `event_on` | 1 | 844.251 | 831.488..864.395 | 950.335 | 937.660..1224.640 | 106.084 | 12.565% | 9/10 | `FAIL` |
| `tensor_parallel` | `event_on` | 2 | 793.202 | 778.666..880.352 | 944.655 | 921.060..1213.630 | 151.453 | 19.094% | 9/10 | `FAIL` |
| `tensor_parallel` | `event_on_nvtx` | 0 | 841.498 | 820.430..857.337 | 1437.295 | 1392.950..1499.510 | 595.797 | 70.802% | 10/10 | `FAIL` |
| `tensor_parallel` | `event_on_nvtx` | 1 | 844.251 | 831.488..864.395 | 1457.750 | 1400.160..2428.270 | 613.499 | 72.668% | 10/10 | `FAIL` |
| `tensor_parallel` | `event_on_nvtx` | 2 | 793.202 | 778.666..880.352 | 1448.580 | 1401.030..2330.290 | 655.378 | 82.624% | 10/10 | `FAIL` |
| `tensor_parallel` | `event_on` (3-rep med, `descriptive_only=True`) | 0..2 | 841.498 | 793.202..844.251 | 950.335 | 944.655..965.215 | 108.837 | 12.934% | — | `FAIL` |
| `tensor_parallel` | `event_on_nvtx` (3-rep med, `descriptive_only=True`) | 0..2 | 841.498 | 793.202..844.251 | 1448.580 | 1437.295..1457.750 | 607.082 | 72.143% | — | `FAIL` |

### All 60 formal `event_on` untrimmed sample comparisons (`30` `expert_replicas` + `30` `tensor_parallel`)

| Case | Rep | Step | Native `off` Actual (ms) | `event_on` Predicted (ms) | Abs Error (ms) | Rel Error (%) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `expert_replicas` | 0 | 5 | 700.166 | 822.590 | 122.424 | 17.485% | `FAIL` |
| `expert_replicas` | 0 | 6 | 655.435 | 781.730 | 126.295 | 19.269% | `FAIL` |
| `expert_replicas` | 0 | 7 | 658.500 | 785.920 | 127.420 | 19.350% | `FAIL` |
| `expert_replicas` | 0 | 8 | 697.545 | 797.620 | 100.075 | 14.347% | `FAIL` |
| `expert_replicas` | 0 | 9 | 672.756 | 1299.530 | 626.774 | 93.165% | `FAIL` |
| `expert_replicas` | 0 | 10 | 668.079 | 778.170 | 110.091 | 16.479% | `FAIL` |
| `expert_replicas` | 0 | 11 | 664.100 | 741.970 | 77.870 | 11.726% | `FAIL` |
| `expert_replicas` | 0 | 12 | 660.386 | 756.310 | 95.924 | 14.525% | `FAIL` |
| `expert_replicas` | 0 | 13 | 667.356 | 770.730 | 103.374 | 15.490% | `FAIL` |
| `expert_replicas` | 0 | 14 | 662.540 | 769.360 | 106.820 | 16.123% | `FAIL` |
| `expert_replicas` | 1 | 5 | 742.683 | 766.710 | 24.027 | 3.235% | `PASS` |
| `expert_replicas` | 1 | 6 | 781.784 | 771.370 | 10.414 | 1.332% | `PASS` |
| `expert_replicas` | 1 | 7 | 782.517 | 765.700 | 16.817 | 2.149% | `PASS` |
| `expert_replicas` | 1 | 8 | 791.570 | 780.930 | 10.640 | 1.344% | `PASS` |
| `expert_replicas` | 1 | 9 | 822.909 | 782.970 | 39.939 | 4.853% | `PASS` |
| `expert_replicas` | 1 | 10 | 775.346 | 776.870 | 1.524 | 0.197% | `PASS` |
| `expert_replicas` | 1 | 11 | 780.659 | 752.510 | 28.149 | 3.606% | `PASS` |
| `expert_replicas` | 1 | 12 | 778.564 | 807.750 | 29.186 | 3.749% | `PASS` |
| `expert_replicas` | 1 | 13 | 745.691 | 809.150 | 63.459 | 8.510% | `PASS` |
| `expert_replicas` | 1 | 14 | 676.718 | 762.690 | 85.972 | 12.704% | `FAIL` |
| `expert_replicas` | 2 | 5 | 697.345 | 759.400 | 62.055 | 8.899% | `PASS` |
| `expert_replicas` | 2 | 6 | 700.753 | 760.420 | 59.667 | 8.515% | `PASS` |
| `expert_replicas` | 2 | 7 | 777.734 | 769.750 | 7.984 | 1.027% | `PASS` |
| `expert_replicas` | 2 | 8 | 752.590 | 793.120 | 40.530 | 5.385% | `PASS` |
| `expert_replicas` | 2 | 9 | 738.918 | 811.590 | 72.672 | 9.835% | `PASS` |
| `expert_replicas` | 2 | 10 | 745.468 | 748.660 | 3.192 | 0.428% | `PASS` |
| `expert_replicas` | 2 | 11 | 724.164 | 755.990 | 31.826 | 4.395% | `PASS` |
| `expert_replicas` | 2 | 12 | 704.250 | 817.550 | 113.300 | 16.088% | `FAIL` |
| `expert_replicas` | 2 | 13 | 767.422 | 770.550 | 3.128 | 0.408% | `PASS` |
| `expert_replicas` | 2 | 14 | 695.669 | 738.680 | 43.011 | 6.183% | `PASS` |
| `tensor_parallel` | 0 | 5 | 848.562 | 957.080 | 108.518 | 12.789% | `FAIL` |
| `tensor_parallel` | 0 | 6 | 843.161 | 964.340 | 121.179 | 14.372% | `FAIL` |
| `tensor_parallel` | 0 | 7 | 857.337 | 981.630 | 124.293 | 14.498% | `FAIL` |
| `tensor_parallel` | 0 | 8 | 851.618 | 966.850 | 115.232 | 13.531% | `FAIL` |
| `tensor_parallel` | 0 | 9 | 841.169 | 953.820 | 112.651 | 13.392% | `FAIL` |
| `tensor_parallel` | 0 | 10 | 824.373 | 950.130 | 125.757 | 15.255% | `FAIL` |
| `tensor_parallel` | 0 | 11 | 820.430 | 1051.260 | 230.830 | 28.135% | `FAIL` |
| `tensor_parallel` | 0 | 12 | 831.316 | 983.010 | 151.694 | 18.247% | `FAIL` |
| `tensor_parallel` | 0 | 13 | 838.480 | 955.130 | 116.650 | 13.912% | `FAIL` |
| `tensor_parallel` | 0 | 14 | 841.827 | 966.090 | 124.263 | 14.761% | `FAIL` |
| `tensor_parallel` | 1 | 5 | 841.017 | 947.500 | 106.483 | 12.661% | `FAIL` |
| `tensor_parallel` | 1 | 6 | 859.606 | 1224.640 | 365.034 | 42.465% | `FAIL` |
| `tensor_parallel` | 1 | 7 | 849.583 | 943.240 | 93.657 | 11.024% | `FAIL` |
| `tensor_parallel` | 1 | 8 | 860.859 | 959.320 | 98.461 | 11.438% | `FAIL` |
| `tensor_parallel` | 1 | 9 | 864.395 | 949.510 | 85.115 | 9.847% | `PASS` |
| `tensor_parallel` | 1 | 10 | 832.483 | 951.160 | 118.677 | 14.256% | `FAIL` |
| `tensor_parallel` | 1 | 11 | 831.488 | 937.660 | 106.172 | 12.769% | `FAIL` |
| `tensor_parallel` | 1 | 12 | 832.953 | 1073.110 | 240.157 | 28.832% | `FAIL` |
| `tensor_parallel` | 1 | 13 | 832.792 | 1078.930 | 246.138 | 29.556% | `FAIL` |
| `tensor_parallel` | 1 | 14 | 847.485 | 943.320 | 95.835 | 11.308% | `FAIL` |
| `tensor_parallel` | 2 | 5 | 799.629 | 954.540 | 154.911 | 19.373% | `FAIL` |
| `tensor_parallel` | 2 | 6 | 804.938 | 954.030 | 149.092 | 18.522% | `FAIL` |
| `tensor_parallel` | 2 | 7 | 806.223 | 971.160 | 164.937 | 20.458% | `FAIL` |
| `tensor_parallel` | 2 | 8 | 880.352 | 950.150 | 69.798 | 7.928% | `PASS` |
| `tensor_parallel` | 2 | 9 | 799.565 | 1213.630 | 414.065 | 51.786% | `FAIL` |
| `tensor_parallel` | 2 | 10 | 786.839 | 935.660 | 148.821 | 18.914% | `FAIL` |
| `tensor_parallel` | 2 | 11 | 786.509 | 935.860 | 149.351 | 18.989% | `FAIL` |
| `tensor_parallel` | 2 | 12 | 780.823 | 939.160 | 158.337 | 20.278% | `FAIL` |
| `tensor_parallel` | 2 | 13 | 778.666 | 921.060 | 142.394 | 18.287% | `FAIL` |
| `tensor_parallel` | 2 | 14 | 778.884 | 932.070 | 153.186 | 19.667% | `FAIL` |

### Root-cause verification for step `> 10%` errors and `active_on_nvtx` `240/240 NOT_RUN`

- **`expert_replicas` `rep 0` (`+17.158%` FAIL vs `rep 1` `-0.704%` & `rep 2` `+4.585%` PASS):** Native `off` (`gpu-h800-0096`) exhibited a `113.884 ms` host-dispatch swing across repetitions (`665.728` / `779.612` / `731.541 ms`), whereas `fake on` predictions stayed tightly clustered at `779.950` / `774.120` / `765.085 ms` (`14.865 ms` spread; sample `9` in `rep 0` also hit a `900.86 ms` host forward stall giving `1299.53 ms` without changing the `rep 0` median `779.95 ms`). Even with exact ~`61 ms` GPU-active compute, Qwen3 MoE at `mbs=1, seq=256` (`64` local experts) spends `~92%` of step time in host Python/PyTorch dispatch.
- **`tensor_parallel` (`+12.565%` to `+19.094%` FAIL across `rep 0..2`):** At `TP=2`, collective sub-operations increase `2.5x` per step (`909–933` vs `364–388`), raising Fake `on` wall time from `677.6–737.6 ms` (`fake off`) to `957.6–1036.3 ms` (`fake on`), and inflating `event_on` `sum_cmd_duration` (`simu_engine` `compute_ms` input, e.g., `781.44 ms` on `rep 0 sample 5`) close to the entire `native off` step (`793.20–844.25 ms`). Adding `~175 ms` of analytical PP/TP/EP/DP communication pushes `event_on` predictions to `944.655–965.215 ms` (`+12.934%` 3-rep median).
- **Diagnostic `active_on_nvtx` (`240/240 NOT_RUN`: `120` `expert_replicas` + `120` `tensor_parallel`):** Identical mechanism as Dense Q6: `CoarseCapture.observed(...)` on `zero_grad_buffer` / `optimizer.zero_grad` emits NVTX `phase=compute` `optimizer_step` ranges (`cmd_uid`s not written to `rank<N>.txt`), triggering `build_active_compute_trace.convert_trace` `ValueError("Compute commands are absent from the complete profiler trace")`.

## Observations vs inferences and verification limits

- **Directly observed:** All `23` RJob statuses, node assignments, `192/192` fake matrix command PASS results, `20/20` CPU admission simulations, `1,440/1,440` attribution sample qualifications (`0` unexplained, `0` orphans), all `192` primary `active_ms` compute rows, `64` descriptive rows, `48` `ov = gpu_activity_ms - active_ms` peer-wait rows, `48` two-way native backward comparison rows, `16` explanatory compute summary rows, `6` `event_on` + `6` `event_on_nvtx` step repetition rows, `60` sample predictions, and exact trace collective sub-op counts from `rank{0,4}.txt` (`364`/`388` for `expert`, `909`/`933` for `tp`, `144` `reduce_scatter` calls/step for `tp`).
- **Inferences:** Attributing `240/240` `active_on_nvtx NOT_RUN` failures to `CoarseCapture.observed(...)` follows the exact exception string and source path already observed in Dense Q6.
- **Verification limits:**
  1. Small `mbs=1, seq=256` Stage-B Qwen3 MoE configurations (`12` layers, `hidden=1024`) spend `~92–94%` of step wall time in CPU framework dispatch (`~51–62 ms` GPU active vs `~666–844 ms` wall time), making both Stage-0 `active_ms` (`4`-stream peer-wait overlap `ov` up to `7.931 ms`) and `event_on` host dispatch overhead (`sum_cmd_duration` `590–800 ms`) amplify relative differences compared with full-size workloads.
  2. Native step references run all `8` ranks on one `8`-H800 node (`0096` for `expert_replicas`, `0204` for `tensor_parallel`), whereas `20261120qwenformal3` runs `1` H800 per rank across isolated single-GPU nodes replaying native `off` operands; multi-rank NCCL waits are necessarily absent from `FakeProcessGroup` (`ov = 0.000 ms`).
  3. Residual policies exclude tiny out-of-CMD scalar/loss bookkeeping (`~0.046–0.096 ms` per sample) under strict source-bound exact count checks; compute (`<= 5%`) and step (`<= 10%`) tolerances and the `5/10/3` untrimmed protocol remain unchanged.
