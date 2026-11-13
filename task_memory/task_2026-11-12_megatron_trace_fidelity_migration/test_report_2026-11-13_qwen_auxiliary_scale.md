# Qwen Fake Auxiliary Gradient Normalization

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Preserved original GPU refusal and CPU-verified the native auxiliary gradient correction. |

## Scope and Expectations

This is P3/P4 work qualification. Keep coarse F/B/optimizer ops and existing5%/10% acceptance unchanged. The diagnostic covers the native step0 of TP1/PP2/DP4/EP2 Qwen and retains the original15-step scheduler horizon. Every local exchange must match exactly before any remote receive is restored. Expected complete coverage:8 ranks x48 MoE boundaries x4 exchanges =1536. DP reductions, TP2, full optimizer state and timing are separate requirements.

## Original Actual GPU Probe — FAIL, Preserved

Submission: `/data/ycfeng/tmp/megatron-qwen-expert-receive-launch-1113f.py` via `bash /data/ycfeng/tmp/megatron-personal-run.sh`. Actual worker command and all eight child commands are in `qwen_expert_receive_submission_1113f.json` and `qwen_expert_receive_probe_1113f.json`.

`exp-1113-193724-980744`: creator i-fengyicheng, current-machine NFS100.96.128.195:/data/ycfeng:/data/ycfeng, codesign/8H800/64CPU/256GB, fixed company image manifestb7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4. Worker Python3.9.18/Torch2.1.2, all8H800 visible. Worker11:53:32–11:54:17UTC (19:53:32–19:54:17HKT), exit1/restart0/node0195; platform and replica Failed. Owner75036 ended1; all26 frozen hashes unchanged before release.

All8 ranks pass160 local-send/receive checks, including the first layer5 backward pair; every rank refuses layer4/microbatch0 backward_combine with exact splits but different local values. Different elements range523549–634603; maximum absolute differences range4.76837158203125e-07–7.62939453125e-06. Failure is intentional strict refusal and cannot be converted to complete work or timing PASS.

Cloud: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/qwen_expert_receive_probe_1113f/`. Selected evidence: `qwen_expert_receive_first_rca_1113h.json`. Exact eight-query platform collector and results remain `/data/ycfeng/tmp/megatron-qwen-expert-receive-rca-1113h/`; all queries succeeded. The application equality refusal precedes worker exit/critical-task cleanup. No OOM/preemption conclusion is needed or inferred; initiating manual-stop actor/reason/time remain UNKNOWN.

## CPU Mechanism and Correction

Command before correction:

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-aux-scale-cpu-1113g.py
```

PASS: actual native AutoScaler and native forward scale block preserve forward values but set auxiliary scale0.125 versus original fake1.0, producing an8x auxiliary gradient difference. This is a gradient mechanism; it does not imply8x compute time.

The fake forward path now calls the actual native AutoScaler using config.grad_scale_func and get_num_microbatches inside the existing compute phase. No explicit8, post-hoc gradient multiplier, flag, timing factor or relaxed equality was added.

Persistent regression: `tests/unit_tests/test_scaling_loss.py::test_fake_moe_auxiliary_gradient_matches_pipeline_loss_scale`, at actual sim_forward_step/sim_backward_step calls. Cases: microbatches4/8, BF16-style absent scale or scale16, last and upstream pipeline roles. Primary and auxiliary gradients both must match logical-step scaling.

```bash
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python -m pytest -q tests/unit_tests/test_scaling_loss.py
timeout 60s /data/ycfeng/tmp/megatron-fidelity-cpu-venv/bin/python /data/ycfeng/tmp/megatron-qwen-aux-forward-cpu-1113h.py
```

Host Python3.10.6/Torch2.1.0+cu121/pytest8.3.5: direct pytest collection has the known `ModuleNotFoundError: transformer_engine` limitation and is not a full import pass. The second command executes actual AutoScaler and actual fake function ASTs with the same persistent test and mocked model call: original source fails auxiliary gradient assertion; corrected source passes8/8. It does not exercise full framework imports. An initial temporary-module binding mistake was repaired before the original red assertion and did not change production behavior.

Python3.9 grammar for both edited files and `git diff --check`: PASS. The corrected company-image import/regression and actual8-rank probe are pending. Native compute remains independently unqualified; no5%/10% timing pass is claimed.


## Isolated Company-Image Test Collection — FAIL, Corrected Entry Pending

exp-1113-200625-722955 failed before EP startup: worker12:07:51–12:08:01UTC/exit2/restart0/node0042, owner98712 exit1, all27 hashes unchanged. Exact incident traceback is `ImportError: cannot import name 'trace_decorator' from partially initialized module 'megatron.profiler'`. The standalone test imported profiler first; earlier complete suites/native training initialize core first. This is an isolated test-entry defect, not an auxiliary-gradient/timing result.

The test now imports the actual AutoScaler through core before profiler.utils. The actual function regression still passes8/8. Full-module zero-GPU regression launcher: `/data/ycfeng/tmp/megatron-qwen-aux-regression-launch-1113i.py`,4CPU/16GB/company image/current NFS/codesign, with exact pytest argv and JUnit path in its receipt. Outcome pending; next GPU probe waits for actual12/12 PASS.


## Zero-GPU Command Execution — Platform Succeeded, Business Unqualified

exp-1113-201210-690812/owner99120 ended normally with5 unchanged hashes, but the0second container executed only directory creation and produced no JUnit. No12/12 test pass is claimed. RJob.submit wraps the entrypoint as `bash -lc "cd <mount> && exec <entrypoint>"`; a raw `mkdir && cd && pytest` entrypoint is replaced by mkdir and never reaches pytest. Source and actual container/JUnit observations are in qwen_auxiliary_regression_command_qualification_1113i.json. Re-run uses an explicit nested `bash -lc` entrypoint, then requires actual JUnit12/12 plus terminal success before GPU submission.


## Actual Company-Image Zero-GPU Regression — PASS

exp-1113-201953-046475 Succeeded; owner86329 exit0. Actual12/12 JUnit tests passed,0 errors/failures/skips; all5 source hashes unchanged before release. The standalone core-first collection path and all main/auxiliary gradient cases are verified by real framework imports in the same image. Exact JUnit, commands, terminal/mount/image and frozen sources: qwen_auxiliary_regression_result_1113j.json and qwen_auxiliary_regression_submission_1113j.json. EP receive GPU effect remains pending.
