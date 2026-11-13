# Local Qwen Backward Branch Diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified the H800 branch results, terminal identity and nine source/input hashes. |
| 2026-11-13 | Recorded the hypotheses, actual CPU preflight and prepared one-H800 local branch probe. |

The first complete backward observation has exact native/fake forward values and exact output/expert/dispatched/routing-score gradients, but layer5 input_gradient differs845elements by at most1.49e-08. The next layer4 strict send still refuses34993elements/max3.81e-06. The earlier same-operand permutation probe found default-mode variation and deterministic-mode repeat equality. This experiment tests the first local backward source; it does not rerun the full strict model or alter any equality.

Rank0/layer5/microbatch0 hypotheses, in priority order:

1. Default expert token-gradient accumulation varies; deterministic expert results stabilize.
2. Router or auxiliary-loss backward leaves a discrepancy after expert accumulation stabilizes.
3. Stable branch gradients leave a combined-gradient discrepancy from BF16 gradient addition.

The probe initializes the actual fake model using the previously executed native-matched command, verifies the selected router initial weight hash against the native audit, then ends after selected local backward work. It evaluates the shared-input graph and two separate branches with production permute and router methods, native dispatched/routing-score gradients, and the native loss scale divided by the actual microbatch count. Every default/deterministic sample and the first results versus retained native/fake input gradients are reported. A negative hypothesis result remains an observation, not a reason to modify tolerances.

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-backward-branches-preflight-1113r.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-backward-branches-launch-1113r.py --dry-run
```

CPU Python3.10.6/Torch2.1.0+cu121: actual production permute is loaded through AST;3x1x4FP32 inputs,3x2expert indices,6x4dispatch gradients and3x2score gradients. Expected gradients are independently accumulated in token order. Default3repeats PASS; deterministic3repeats PASS; all branch sums equal common-input backward. Fault injection preserves the original computation exception and restores deterministic state: PASS. This validates the decomposition entrypoint; actual native BF16/router operands remain to be tested on H800.

The locally installed Torch2.1.0 API documentation requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 for deterministic CUDA BLAS operations. Both GPU modes use the same explicit :4096:8 setting, and the forward score comparison checks equality against native values. The old native run did not record this workspace setting, so an algorithm difference versus that native run remains a verification limit even when the new local modes repeat exactly.

Actual GPU `exp-1113-211533-581415` completed on H800 node0240, UUID GPU-8db1f922-e759-103b-ce15-62c62104a2a3, Python3.9.18/Torch2.1.2/CUDA12.1. Router initial weight hash matches native (`1dcf82c8322b1ffd188bb830169f17abc7edf9b019acea5a636c4b3461240ea6`); all retained local operands match; routing scores are exact in both modes. Native loss scale1.0/microbatches8 gives aux-loss backward scale0.125.

| Quantity | Default20repeats | Deterministic20repeats |
| --- | --- | --- |
| Expert gradient versus first repeat |19nonexact, max2.9802322387695312e-08, up to9837elements | All exact |
| Router gradient versus first repeat | All exact | All exact |
| Combined input gradient versus first repeat |19nonexact, max1.1920928955078125e-07, up to8145elements | All exact |
| Common-input gradient versus independently computed branch sum | All20nonexact | All20exact |
| First result versus retained native input gradient |2613elements, max1.1920928955078125e-07, relativeL2 0.0007024503713106579 |863elements, max1.4901161193847656e-08, relativeL2 0.00021529381611903734 |
| First result versus retained fake input gradient |2102elements, max1.1920928955078125e-07, relativeL2 0.0006853743376498387 |598elements, max1.4901161193847656e-08, relativeL2 0.0002186442789721523 |

The first default versus deterministic expert reference differs9370elements/max2.98e-08, while the router reference is exact. Their combined gradients differ2202elements/max1.19e-07. This directly supports H1 and narrows H2: the production expert-branch accumulation varies on identical operands, whereas the measured router branch is repeat-exact and identical across modes. Deterministic common-input gradients equal the independent branch sums, so this experiment provides no evidence of a separate unstable final-addition path under stable branches. Default branch-sum differences do not isolate final addition because the expert branch is independently reevaluated and already varies.

This does not prove that every original layer5 differing element or downstream layer4 difference has the same cause. Deterministic fake/local calculation alone still fails equality against the old default native gradient. Next action is a matched native/fake deterministic work audit, with both sides retaining explicit mode/environment identity and unchanged strict local-send equality. No ordinary F/B timer defect follows from this numerical finding.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-backward-branches-launch-1113r.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-consume-backward-branches-1113r.py
```

Personal API reinspection confirms creator i-fengyicheng, exact approved company image/current local NFS, Succeeded/container0/restart0 and launcher35237exit0. All9source/input hashes were checked before release. Complete local experiment and qualified operands PASS; full-model state/timing remain pending. Local artifacts: qwen_backward_branches_1113r.json and qwen_backward_branches_submission_1113r.json. Durable cloud artifacts: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_backward_branches_1113r/backward_branches.json` and `backward_branch_tensors.pt`.


Matched native preparation after the local result: audit_old_dense_work.py adds an audit-only --deterministic-algorithms flag and records the actual Torch mode; run_old_qwen_native_work.py forwards that flag and checks each native audit mode. CPU CLI/guarded actual Torch-call preflight PASS. Actual runner dry-run selects exactly expert_replicas/world8/microbatches8, trace-off/overlap-off, two complete steps (1warmup+1observed). The two-step reference is a causal work audit and does not replace formal5warmup/10measured/3repetitions. CUBLAS_WORKSPACE_CONFIG=:4096:8 and CUDA_DEVICE_MAX_CONNECTIONS=1 match the local probe; native GPU/state qualification is pending.


Global-mode admission correction: exp-1113-212126-972725 was intentionally stopped through the required personal rjob_stop.sh after recognizing that reachable native forward uses CUDA torch.histc, listed as unsupported by the installed Torch2.1.0 deterministic-mode documentation. No native business result or histc exception was observed; company runtime is Torch2.1.2, so the decision is a compatibility preflight based on documented behavior and inspected reachable code, not a measured native failure. Stop requested2026-11-13T21:26:09+08:00 by i-fengyicheng, after platform transitioned toRunning. Platform/replicaStopped; owner71324exit0;12hashes verified before source edit. The returned container snapshot remainsrunning; direct Pod GET was forbidden403. No unreturned exit code, device result or initial GPU work is inferred. Receipt qwen_native_deterministic_work_submission_1113s.json preserves the original mode, source hashes and stop evidence.

The global --deterministic-algorithms audit path is replaced by --deterministic-backward. The existing native/fake observe_work wrapper enables Torch deterministic algorithms only during the actual backward call, records every observed mode and restores the previous mode after success or failure. Forward remains under its original mode, including native histc. The native runner checks the actual modes for all8backwards/rank/step. CPU preflight5/5PASS: forward mode unchanged with histogram call, actual backward gradient/mode, failure restoration, existing-mode restoration and the actual native/fake phase call site. Python3.10.6/Torch2.1.0+cu121.

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-deterministic-backward-preflight-1113t.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-qwen-native-deterministic-backward-launch-1113t.py --dry-run
```

Prepared successor is one8H800/codesign replica,64CPU/256GB, exact company image/local NFS,1warmup+1observed complete steps in expert_replicas only. Both native and future fake use CUDA_DEVICE_MAX_CONNECTIONS=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8. Native GPU/work/state results remain pending; formal5/10/3 and strict equality are unchanged.


Affected existing work-audit/observer regressions:16/16PASS in3.19s, with one existing Torch TypedStorage deprecation warning. Tests preserve actual MoE forward/backward snapshot hooks, tensor identities, optimizer observations and original replay-exception behavior.

```bash
TMPDIR=/data/ycfeng/tmp timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/profiler/test_work_audit_moe_snapshot.py tests/unit_tests/profiler/test_work_audit_tensor_identity.py tests/unit_tests/profiler/test_work_audit_optimizer.py tests/unit_tests/performance/test_qwen_backward_observation.py
```

Successor submitted as exp-1113-213051-270158, source77002d4, launcher28344;12source/input files are frozen until terminal verification. Business and device results are not yet available. The local CPU preparation scripts /data/ycfeng/tmp/megatron-qwen-deterministic-prepare-1113u.py and its corresponding launch script reuse the existing pipeline/expert inspectors, requiring the native Succeeded receipt and completed result before any submission. Expected128pipeline tensors/384step0expert boundaries are pending verification.
