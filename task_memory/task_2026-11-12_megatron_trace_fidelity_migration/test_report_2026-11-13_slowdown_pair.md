# Archived slowdown pair and CPU runtime qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified archived model/scaler identity, repaired a missing CPU dependency in an isolated environment, and reproduced the archived prediction. |

## Scope

This is the P3/P6B slowdown-asset prerequisite. It establishes paired artifact identity and loading under a pinned CPU runtime. H800 overlap accuracy and held-out predictive quality remain unqualified. No active predictor configuration or simulator behavior was changed.

## Evidence and results

The two files under `SC26-AE/evidence/shared_task2/predictor/` match the corresponding original `training_testing/output/` entries in that archive's `artifact_manifest.json`:

| Artifact | Size | SHA256 | Result |
| --- | ---: | --- | --- |
| xgb_model.json | 412174 | 6f9474775b1c60a0489abf1f314af1f9366a87d515bb629f9430a12dc605e06e | PASS |
| standard_scaler.json | 616 | 71fdebff4a797f860f2f9f4088c9f0bdf6ca83ae01df303ca6ddb573df9fa16b | PASS |

The other model in `Echo-slowdown/training_testing/output/` differs and was not paired with this scaler.

First loading attempt under `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python` failed at `prediction_api.py:5`: `ModuleNotFoundError: No module named 'xgboost'`. That environment was left unchanged. Creating a separate Python3.10 venv initially reported `ensurepip is not available`; its isolated interpreter was created successfully. The installed pip23.1.2 documents `--python`, which was used to install into that interpreter without a system package change.

```bash
/usr/bin/python3 -m venv /data/ycfeng/envs/megatron-slowdown-cpu
env HTTP_PROXY= HTTPS_PROXY= ALL_PROXY= http_proxy= https_proxy= all_proxy= TMPDIR=/data/ycfeng/tmp /data/ycfeng/tmp/stepmind-env/bin/python -m pip --python /data/ycfeng/envs/megatron-slowdown-cpu/bin/python install --no-cache-dir --index-url http://mirrors.i.basemind.com/pypi/simple/ --trusted-host mirrors.i.basemind.com 'xgboost==2.1.0' 'pandas==2.2.0' 'numpy==1.26.4' 'scipy==1.11.4' 'scikit-learn==1.3.0'
```

Install log: `/data/ycfeng/tmp/megatron-slowdown-cpu-install-1113.log`. XGBoost, pandas, scipy and scikit-learn versions follow `Echo-slowdown/environment.yaml`; numpy1.26.4 is pinned for this environment. The verified interpreter is Python3.10.6. Imports and both independent predictor instances exited0.

Prediction execution used `PYTHONDONTWRITEBYTECODE=1 TMPDIR=/data/ycfeng/tmp /data/ycfeng/envs/megatron-slowdown-cpu/bin/python`. It loaded `Echo-slowdown/training_testing/prediction_api.py` through `importlib.util.spec_from_file_location`, instantiated `SlowdownPredictor` twice with the exact paired paths, and called `predict_slowdown` using the existing `predict.py` sample: ground_truth1, compute50, memory60, DRAM70, achieved occupancy80, maximum occupancy90, L1 hit95, L2 hit85, overlap ratio0.5.

| Quantity | Archived value | Actual value | Absolute difference | Relative difference |
| --- | ---: | ---: | ---: | ---: |
| Predicted execution time, sample units | 1.2976043224334717 | 1.2976043224334717 | 0 | 0% |
| Predicted slowdown factor | 0.5952086448669434 | 0.5952086448669434 | 0 | 0% |
| Maximum independent reload delta | 0 | 0 | 0 | undefined: reference zero |

**PASS:** exact archived prediction and independent reload equality. These are model-loading comparisons, not measured GPU times. Structured evidence, the original failure and the recovery are retained in `slowdown_archived_pair_1113.json`.

## Limits and next action

The archived dataset is absent both from this checkout and from the two exact historical output paths inspected. Its reported validation/test MSE was not rerun. The original archive explicitly states `runtime_measurement_requires_external_two_gpu_qualification`; successful loading does not remove that limit. Retain this pair as a verified loading candidate and qualify measured H800 overlap before accepting it for the final old/new comparison. Rebuild and qualify through the existing training workflow if the required measurement provenance cannot be recovered.
