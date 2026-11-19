# Target Timing Case Registry

`target_timing_cases.py::CASES` drives the existing Dense matrix scripts, the native timing launcher, Q6 arithmetic/attribution and simulation assembly. Dense retains its formal2 marker, command order, 48 commands and exact protocol. Further Qwen cases supported by the qualified target replay need one registry entry describing topology and the native/operand receipts; CLI choices and callers derive their identities from the registry. New capture/replay capabilities are not implied by a registry entry.

| Case | World | TP / PP / DP / EP | GBS | Microbatches | Fake jobs |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 4 | 1 / 2 / 2 / 1 | 8 | 4 | 4 x 1 H800 |
| expert_replicas | 8 | 1 / 2 / 4 / 2 | 32 | 8 | 8 x 1 H800 |
| tensor_parallel | 8 | 2 / 2 / 2 / 2 | 16 | 8 | 8 x 1 H800 |

## Protocol And Counts

Every invocation has 5 warmup + 10 measured steps; every mode has 3 independent repetitions. Each Qwen rank job runs 12 fresh processes: repetition-0 `on` first, then repetition-0 `off`, `nvtx`, `on_nvtx`, and the unchanged four-mode order for repetitions 1 and 2. Dense's original off/on/nvtx/on_nvtx order stays intact.

`on` supplies formal unprofiled CUDA-event traces. `on_nvtx` supplies fake GPU-active attribution. `off` and `nvtx` explain CMD perturbation, not substitute formal inputs.

Both Qwen cases have identical top-level counts:

| Rank | Mode | Coarse records / 10 steps | PP records | Raw records | Nsight |
| --- | --- | ---: | ---: | ---: | --- |
| 0–3 | on / on_nvtx | 260 | 160 | 420 | only on_nvtx |
| 4–7 | on / on_nvtx | 340 | 160 | 500 | only on_nvtx |
| every rank | off / nvtx | 0 | 0 | 0 | only nvtx |

Every invocation replays 15 exact reduction windows, 15 exact TP/EP parallel windows and 120 original PP receives. Every measured step has 8 get_batch, 8 forward_step, 8 backward_step, 1 dp_allreduce and 1 optimizer_step; ranks 4–7 additionally have 8 loss_func. Stage 0 has 8 send_forward and 8 recv_backward; stage 1 has 8 recv_forward and 8 send_backward. TP/EP communication metadata is nested within coarse commands, not extra top-level records. Per case: 96 invocations, 1,440 rank-steps, 14,400 coarse and 7,680 PP records. dq's expert rank-0 260 and TP rank-4 340 records corroborate the derivation, but dq is not formal timing evidence for the changed diagnostic context.

## Native References And Configuration

`submit_target_native_timing.py` prepares one 8-H800, 64-CPU, 256-GB, single-container job per Qwen case. It runs repetitions 0/1/2 off before repetitions 0/1/2 nvtx, each in a fresh distributed process. `run_target_native_timing.py` invokes `capture_target_native_timing.py` (which delegates to unchanged `capture_target_native.py` inside the `train_step` `deterministic_backward(True)` wrapper without the work audit). It validates all 8 rank reports, sample membership, `timing_deterministic_backward == True`, `deterministic_graph_scope == "train_step"`, optimizer success and finite norms, and hashes each rank report. Distributed step = maximum completion time among corresponding rank samples, before computing the within-repetition median. Native release independently checks terminal/container/image/NFS/cloud/source/plan evidence and publishes a business-hash-bound verified reference. Failed or live jobs stay unreleased.

Training arguments are extracted from the accepted native work command, stripping capture-only arguments (`--parallel-input-directory`, `--audit-work`, `--deterministic-backward`, timing/output/target controls), not reconstructed from defaults. The fake configuration report is hash-checked and its argument vector must equal this extracted vector. The exact 96-token vectors and original receipt hashes are recorded in `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_qwen_formal_preparation_20261119.json`. Expert uses native work 20261117x / operands 20261118d; TP uses native work 20261118r / operands 20261118v. Both use readiness 20261119zzdi.

Common settings include BF16, TE, 12 layers, hidden 1024, FFN 3072, 16 heads, kv_channels 128, QK layernorm, GQA 4 groups, RMSNorm epsilon 1e-6, SwiGLU, no linear bias, untied embeddings, vocabulary 49152, sequence 256, 32 experts, MoE FFN 512, top-k 4, grouped GEMM, auxiliary loss coefficient 1e-3, alltoall dispatcher, MBS 1 and zero dropout. No fusion/TE/routing flags or defaults are overridden. Both worker recipes inherit the accepted CUDA libraries, `CUDA_DEVICE_MAX_CONNECTIONS=1` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

The accepted native operand captures (`20261117x` and `20261118r`) used `deterministic_backward=true` (`train_step` scope) so `qwen_parallel_replay.py`'s bitwise `torch.equal` check matches across independent processes. Under the matched-configuration rule, both Qwen native timing (`capture_target_native_timing.py`) and fake timing (`target_qwen_fake_work.py`) run with `deterministic_backward=True` (`deterministic_graph_scope == "train_step"`).

Fake `routing_steps` identifies each measured ordinal's original rank audit, MoE snapshot (rank/step/path/record counts) and exact original parallel-operand checks. It does not claim to capture a second fake routing tensor dump. Existing qualified snapshots retain routing indices/scores and tokens_per_expert. Native timing exposes rank/sample and enclosing aten/NVTX launch provenance, but unchanged capture does **not** expose native per-step routing indices, expert counts or all-to-all split vectors. Thus exact native-timing versus replay route equality is currently unobserved. If load mismatches appear, the lead should authorize a separate diagnostic route observer, or review a proposed frozen-capture enhancement; do not infer equality from seed/topology or add device-to-host route reads to formal timing silently.

## Phase Membership And Residual Policies

Both sides use identical membership from the registry:

| Phase | CMD membership |
| --- | --- |
| forward | get_batch, forward_step, loss_func |
| backward | backward_step, dp_allreduce, ep_allreduce, tp_allreduce, finalize_model_grads |
| optimizer | optimizer_step |

`core020_capture.py::parallel_collective` attributes expert all-to-all, TP gather/scatter/reductions and get_batch broadcast under their enclosing coarse operation, with communication ranges excluded from compute. GPU routing/permutation/TE kernels inside forward/backward stay in those compute phases. `gradient_buckets` and `finalization_allreduce` retain DP/expert-replica and TP/embedding reductions under dp_allreduce; compute scaling/packing work in that coarse scope stays backward. Optimizer reduction communication stays excluded while optimizer compute remains optimizer. The total is the independent CMD-owned complete-step GPU-active union, not a sum of phase medians. Residuals do not enter any phase or total.

Qwen native and fake residual policies are **unknown**, separately. Every measured sample retains every out-of-CMD activity (not just the eight examples), its enclosing launch NVTX/aten ranges, activity kind/count, and grouped union/sum times. Compact launch provenance summaries are also written as `.launches.json`, including warmup steps. No Dense token/scalar/loss-reporting allowance is inherited. Without an accepted policy, Qwen compute stays UNQUALIFIED even if zero residuals are observed.

The lead can add a source-bound, exact-count, provenance-selected policy dictionary in the case's `residual_policies["native"]` or `["fake"]` entry. It must identify the case, capture kind, independent evidence, source sha256, and exact counts/selectors for every rank. The other capture remains unqualified. Registry files are source-bound by GPU and CPU readers: change policies only after affected readers are terminal and released; refresh source-bound plans and use fresh analysis markers afterward.

Q6 retains ten-sample within-repetition medians and all sample errors/spreads. Each case/rank/repetition has independent total/forward/backward/optimizer comparisons at <=5%; event_on distributed step comparisons are <=10%. Repetition r pairs with r; ordinal s from all 8 ranks forms one simulation. Actual zero has undefined relative error. Cross-repetition medians and alternative trace modes are explanatory only. No trimming, tolerance changes or post-hoc scaling occur.

Qwen simulation uses world/local 8, PP2, TP1 or TP2, EP2, 8 microbatches, H800_SXM and the unchanged analytical backend. `simulate_trace_step.py --require-measured-collectives` rejects unmeasured group-size/placement profile adaptation instead of using the backend's closest-configuration factor. The simulator files are not changed. Measured intra-node TP2 broadcast is allowed; intra-node broadcast4/inter-node broadcast2 and unmeasured allreduce group3 fail clearly. Existing analytical byte interpolation and reduce-scatter volume semantics are unchanged. Missing trace/operator support is retained as a simulator failure, never replaced with an estimate.

## Isolation And Expected Order

All GPU launchers share the existing receipt-based accounting in `submit_target_dense_timing_matrix.py`. Zero-GPU receipts do not count. Any committed task GPU blocks a new 8-GPU native job; a new fake rank must keep the total <=8. Unresolved/unbound live jobs fail admission. Every concurrently active GPU node is excluded through one single-value metadata.name NotIn requirement per node, in every required nodeSelectorTerm. Submit owners serially until each job has a bound node; then the next owner can establish its exclusion set.

Fake TMPDIR is `/tmp/q6-{tp}-r{rank}` with a fresh `/00`–`/11` child; native is `/tmp/q6-n{tp}` with `/00`–`/05`. The modeled pymp/listener AF_UNIX paths are <=107 bytes for all ranks/commands. Compiler caches stay in each command's local child. Outputs use fresh case/marker directories under the accepted cloud base; the code never uses platform queries or cloud I/O during this implementation session.

Recommended order after Dense and every source-bound reader release: merge, regenerate plans from MAIN, native expert, native TP, fake expert eight-node wave, fake TP eight-node wave, then formal analysis. Native residual attribution can run on 0-GPU CPU workers after native release. For each fake wave, launch the 0-GPU admission worker as soon as all repetition-0 on commands complete; it binds the completed command outputs, not the still-mutating rank-job business/receipt. It does not require full matrix release or a native step reference and does not produce Q6 verdicts.

At dq's observed 5.3 / 7 minutes per on_nvtx invocation, 12 sequential invocations suggest about 64 / 84 minutes for each eight-rank wave if that rank/mode cost is representative. This is a planning extrapolation, not measured formal duration; different modes, stage workloads and original operand I/O can change it. No no-audit 8-GPU native timing duration exists locally, so total duration is approximately 148 minutes of fake waves + six expert native invocation durations + six TP native invocation durations + queue/release overhead. Measure the first native off invocation before assigning a numeric native/overall ETA. A nominal 23:45 HKT Dense completion on November 19 is a dependency estimate, not authorization to bypass receipt admission.

## Lead-Owned Commands From MAIN

No real dry-run, platform query/submission or cloud read/write is performed here. Run these only in the established personal StepMind environment after merging and releasing affected readers. The target worker interpreter is not necessarily the personal SDK launcher interpreter; select the existing authenticated StepMind Python for the submission scripts, which pin the target interpreter inside their worker commands.

```sh
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions
export STEPMIND_BACKEND=rjob
T=task_memory/task_2026-11-12_megatron_trace_fidelity_migration
TARGET_PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
source /data/ycfeng/steptron/task_memory/task_2026-09-23_mopd_r1distill1p5b_math_disagg/rjob_env.sh
SDK_PY="$STEPMIND_PYTHON"
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-target-reductions

$TARGET_PY -B tests/integration/megatron_fidelity/target_dense_timing_matrix.py --case expert_replicas --marker 20261119qwenformal
$TARGET_PY -B tests/integration/megatron_fidelity/target_dense_timing_matrix.py --case tensor_parallel --marker 20261119qwenformal

$SDK_PY -B tests/integration/megatron_fidelity/submit_target_native_timing.py --case expert_replicas --marker 20261119qwennative --dry-run
$SDK_PY -B tests/integration/megatron_fidelity/submit_target_native_timing.py --case tensor_parallel --marker 20261119qwennative --dry-run

$SDK_PY -B tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py --case expert_replicas --marker 20261119qwenformal --rank 0 --dry-run
$SDK_PY -B tests/integration/megatron_fidelity/submit_target_dense_timing_matrix.py --case tensor_parallel --marker 20261119qwenformal --rank 0 --dry-run

$SDK_PY -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py --case expert_replicas --kind admission --marker 20261119qwenadmission_expert --dry-run
$SDK_PY -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py --case tensor_parallel --kind admission --marker 20261119qwenadmission_tp --dry-run

$SDK_PY -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py --case expert_replicas --kind native --native-marker 20261119qwennative --marker 20261119qwennativeq6_expert --dry-run
$SDK_PY -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py --case tensor_parallel --kind native --native-marker 20261119qwennative --marker 20261119qwennativeq6_tp --dry-run
$SDK_PY -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py --case expert_replicas --kind formal --native-marker 20261119qwennative --marker 20261119qwenq6_expert --dry-run
$SDK_PY -B tests/integration/megatron_fidelity/submit_target_dense_q6_analysis.py --case tensor_parallel --kind formal --native-marker 20261119qwennative --marker 20261119qwenq6_tp --dry-run
```

The sourced environment and `STEPMIND_PYTHON` are the same established personal SDK route documented by Dense. No environment setup is executed in this implementation session and no installation is authorized. All fake ranks 0–7 need their own reviewed dry-run. Formal analysis dry-runs intentionally refuse until the native and all eight fake receipts have successfully ended and been released. Native/admission CPU dry-runs preserve their own prerequisite semantics.

Fake release: `release_target_dense_timing_matrix.py --case CASE --marker 20261119qwenformal --rank RANK --owner-exit-code 0`. Native owners perform release checks automatically; an independent retry uses `submit_target_native_timing.py --case CASE --marker 20261119qwennative --release-owner-exit-code 0`. Preserve actual failed owner exit codes instead of substituting zero. Do not resubmit existing markers.
