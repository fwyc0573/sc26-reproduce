# Qwen TP2 rank7 NaN diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Confirmed the real loss-mask/main-gradient failure chain and verified the corrected TP2 rank1/rank7 15-step fit. |
| 2026-11-13 | Captured the first NaN autograd node and prepared targeted loss/projection observations. |

## Exact scenario and observed failure

The corrected fixed-routing fit passed TP2 rank0, then TP2 rank7 failed its first native gradient-finalization check. The diagnosis retains TP2/PP2/DP2/EP2, BF16, 12 layers, hidden1024, 32 experts/top-k4, 8 microbatches, one warmup/one measured step, trace off and the native NaN guard. A diagnostic success is not a functional fit or timing pass.

Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-rank7-anomaly-launch-1113.py`. Worker command and hashes: `old_qwen_tp2_rank7_anomaly_submission_1113a.json`. Model command and outcome: `old_qwen_tp2_rank7_anomaly_1113a.json`.

Job `exp-1113-125911-178693` ran as i-fengyicheng on H800/codesign node0240, with the exact pinned b707 image and local NFS source verified. Platform and replica Succeeded, container exit0/restart0; workload subprocess exited1, as required by this expected-failure diagnostic. Worker Python3.9.18. GPU UUID is retained in the result.

Expected: a nonzero model exit and named backward function returning NaN. Actual: `_LinearBackward` returned NaN in its0th output. Diagnostic PASS; Qwen functional fit FAIL. Forward traceback follows `Attention.forward -> self.linear_proj(core_attn_out) -> TELinear.forward -> transformer_engine/pytorch/module/linear.py:932`. The forward call identifies an attention projection, but interpreting its0th backward output requires checking the exact TE function signature and fused-accumulation behavior.

Raw log: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_tp2_rank7_anomaly_1113a/anomaly.log`; selected local inspection: `/data/ycfeng/tmp/megatron-qwen-rank7-anomaly-1113.log`.

## Next hypotheses, recorded before execution

1. Fake TP nonzero-rank batch generation leaves `loss_mask` uninitialized through torch.empty. Prediction: observed mask and resulting loss/gradient are invalid; the deterministic CPU seam will return poisoned allocator values instead of the provided dataset mask.
2. Projection activation or incoming gradient is already nonfinite independently of that mask. Prediction: projection forward operands or output gradient observations expose the first nonfinite value before `_LinearBackward`.
3. TE backward creates NaN despite finite activation, weight and incoming gradient. Prediction: all observed operands are finite while the same node fails.

A second diagnostic uses loss/projection boundary summaries only, keeps the model command/native guard unchanged, and writes separate1113b output/cache. It must not be interpreted as timing evidence. No epsilon, tolerance, clipping or guard change is proposed.

## Deterministic CPU reproduction before correction

Command: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_scaling_tp_batch.py --tb=short`. Python3.12.13/Torch2.11.0+cu130. Actual **6 FAILED/6 PASSED in2.55s**. Log `/data/ycfeng/tmp/megatron-qwen-tp-batch-red-1113.log`.

The regression executes actual get_batch_on_this_tp_rank -> sim_get_batch -> sim_loss_func method bodies, with GPU transfers and broadcast observation substituted. It supplies a real mask with both valid and masked positions; torch.empty is poisoned with zeros orNaNs. TP rank0 passes in first/last/single-stage layouts. TP rank1 skips its available iterator; last/single-stage loss becomesNaN. This reproduces undefined mask semantics independently of TE and shows the native mask must come from the supplied dataset, but does not alone prove the original GPU failure's initiating value.

Targeted GPU observation submitted as exp-1113-130736-314960, launcher53630, same1H800/codesign configuration and separate1113b artifact/cache paths. Primary Dense continues; no code read by that measurement was edited.

## Boundary observation and anomaly limitation

Second probe exp-1113-130736-314960 captured10observations before failing `_LinearBackward`0thoutput again. All six projection forward operands/weights/outputs were finite, as were the last two observed output gradients. Loss mask shape1x128 hadmin=max1.0019378662109375 andsum128.248046875, not the valid dataset mask; loss7.741564750671387 was finite. This run does not support immediate nonfinite mask input as the first observed failure.

Exact upstream TE commit5b90b7f, matching installed package1.3.0+5b90b7f, has `_Linear.forward` weight as argument0, and `_Linear.backward` returns wgrad first. Its fused-accumulation/DDP path writes real weight.main_grad, sets grad_added_to_main_grad, then returns a torch.empty placeholder unless zero_out_wgrad is set. Therefore anomaly's0thoutput can be the unused placeholder; it cannot establish actual model-gradient NaN. This corrects the earlier interpretation rather than hiding the observation. Raw fetched source for inspection: `/data/ycfeng/tmp/megatron-te130-linear.py` and`megatron-te130-base.py`; worker source identity has not yet been compared to this public source.

Next prediction, recorded before execution: native gradient-finalization failure must coincide with nonfinite actual main_grad. Run the original batch behavior without autograd anomaly, retaining the original guard, and observe every actual backward's nonfinite main_grad plus loss masks. This bypasses only the new diagnostic check; no native model guard is disabled. If main_grad remains finite, the earlier native failure is not reproduced. The CPU dataset-mask fix is prepared and23CPUchecks pass, but the diagnostic deliberately retains original batch source until its capture completes.

## Actual native-gradient failure chain

Probe exp-1113-131225-079970 ran without diagnostic autograd anomaly checks and retained the original native gradient guard. Submission/model reports are old_qwen_tp2_rank7_native_gradients_submission_1113a.json and old_qwen_tp2_rank7_native_gradients_1113a.json. Platform/replicaSucceeded, containerexit0/restart0; model subprocessexit1. The expected-failure diagnostic PASS requires nonfinite actual main_grad and the original native rejection, not an anomaly placeholder.

Observed first step:8backwards, all56observed main_grad tensors finite. Original uninitialized masks contain arbitrary finite values (firstsum128.248046875; later3.0328676193500666e-36). On iteration1/microbatch0, mask is allzeros, sum0; per-token losses remain finite; loss becomesNaN, and44actual main_grad tensors become nonfinite. Subsequent finalization rejects the same native NaN-local-grad condition. This supports the uninitialized mask hypothesis and demonstrates why its allocator-dependent first occurrence changes between runs. Raw cloud log remains in the task-owned native_gradients_1113a directory; local inspection is `/data/ycfeng/tmp/megatron-qwen-rank7-native-gradients-1113.log`.

## Correction and affected-case verification

get_batch_on_this_tp_rank now consumes the provided dataset iterator for every fake TP rank, reusing the same transfer and stage-specific broadcast record paths. It removes the entire independent random/uninitialized nonzero-rank batch path. Rank0 fields remain the same; the later sequence-parallel slicing remains unchanged. Gain: valid loss masks and actual dataset token/attention/position values on nonzero fake TP ranks. No fallback constant, epsilon, gradient rescale, disabled native guard or trace schema change is introduced. Native/fake exact DP sample and operator identity still require their own audit.

CPU green command: `PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_scaling_tp_batch.py tests/unit_tests/transformer/moe/test_fixed_routing_sequence_parallel.py tests/unit_tests/profiler/test_sim_routing_skew.py --tb=short`. Actual23PASSED in3.03s. Log `/data/ycfeng/tmp/megatron-qwen-tp-batch-green-1113.log`. The12batch tests require valid loss/gradient, exact dataset fields/sequence slices, iterator consumption and unchanged communication-record names in first/last/single-stage layouts for TP0/1 under zero/NaN allocator poison. Routing11checks remain passing.

Affected GPU regression uses TP2 rank1(first stage) andrank7(last stage), each5warmup+10measured complete steps, 8F/8B/1finalization/1successful finite optimizer perstep. It is functional prerequisite validation, not formal timing, matched-native identity or5%/10%acceptance. Exact launcher `/data/ycfeng/tmp/megatron-qwen-tp2-batch-fixed-fit-launch-1113.py`; separate batch_fixed_fit_1113a cache/output. Job `exp-1113-131550-154755` completed: both rank1 and rank7 returned0, each with15steps (5warmup/10measured), exactly8F/8B/1finalization/1successful finite optimizer perstep. Rank1 gradient norm is0 for all steps with the unqualified generated pipeline gradient; rank7 norms range from0.33464628293494986 to2.9183935956616986. These values are finite-functionality evidence and do not establish native-equivalent gradients. Platform and replicaSucceeded, containerexit0/restart0, node0162; personal creator, local NFS source and pinned image verified after launcher exit. The worker source hashes match the files being committed. Business evidence: `old_qwen_tp2_batch_fixed_fit_1113a.json`; submission and post-launcher terminal evidence: `old_qwen_tp2_batch_fixed_fit_submission_1113a.json`. Raw logs and samples remain under `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/old_qwen_tp2_batch_fixed_fit_1113a/`.

Final affected CPU rerun: the same23checks passed in3.05s. `git diff --check` and Python3.9 grammar checks passed for the changed core function, regression and retained diagnostic script. No complete Qwen work-identity or timing pass is claimed.
