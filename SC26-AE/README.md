# SC'26 AE Fake-Level Workflow

This is the SC'26 AE operator entry point. The intended shell-driven workflow is:

```text
Task1 workload tracing
  -> Task2 slowdown dataset / predictor
  -> Task3 end-to-end simulation
```

A second path accepts a stored functional profiling/predictor bundle and runs Task3 directly on
the CPU. This README describes the requested fake-level functional workflow. It does not claim
multi-node distributed accuracy and does not modify
`2026-SC-first-submission/sc25-ad-ae/for-paper-authors/sc26-ad.tex`.

## Hardware and topology

| Task | Runtime hardware | Fake/simulator topology |
|------|------------------|-------------------------|
| Task1 GPT-175B | One physical GPU; execute fake ranks sequentially | `fake_world_size=1024`, `PP=8`, `TP=8`, `DP=16`; trace only `0,128,256,384,512,640,768,896` |
| Task1 Qwen3-A3B | One physical GPU; execute fake ranks sequentially | `fake_world_size=256`, `PP=8`, `TP=8`, `EP=4`, `DP=4`; trace `0,8,16,...,248` (PP×EP representatives) |
| Task2 | **Exactly two GPUs**; never downgrade to one GPU | Echo-slowdown dataset, training, reload, and prediction |
| Task3 Fresh | Inputs produced by Task1/Task2; simulator may run on CPU | Analytical backend, `local_size=8`, overlap enabled |
| Task3 functional prebaked | CPU-only | Verified functional bundle with synthetic execution |

Task1 NCU/slowdown workload collection is limited to **global rank 0** because the slowdown
dataset needs one representative DDP rank:

```json
{
  "rank_scope": "global_rank_0",
  "rank_ids": [0],
  "physical_gpu_count": 1,
  "missing_kernel_count": 0
}
```

This does not reduce model-level Task1 coverage: GPT retains eight PP representative ranks, while
Qwen3-A3B retains all 32 PP×EP representative ranks for its 256-rank topology.

## Docker Image

```
fengyicheng/megatron-h800:v1.3-ae
```

Contains two Conda environments (`megatron_env` for Task 1/Task 3, `echo_slowdown` for Task 2), Nsight Systems 2024.4.2, and Nsight Compute 2024.3.2.

## Pre-baked Dataset (CPU-only Task 3)

- **URL:** <https://huggingface.co/datasets/ethanffeng/sc-26-dataset>
- **File:** `sc26_ae_functional_final_20260723T040001_b2c4376.tar.gz`

Extract and point `PREBAKED_ROOT` at the extracted directory when running CPU-only Task 3.

## Environment requirements

Real runs use the reviewed worker image/runtime. A controller without these fixed paths must fail
immediately; do not switch interpreters or fabricate GPU evidence:

| Purpose | Fixed path/requirement |
|---------|------------------------|
| Task1 and Fresh Task3 | `/opt/conda/envs/megatron_env/bin/python` and its matching `torchrun` |
| Task2 | `/opt/conda/envs/echo_slowdown/bin/python` |
| Functional prebaked Task3 on a CPU controller | `python3` plus `PYTHONPATH=$PWD/SC26-AE/.cpu-pydeps`, created by `SC26-AE/setup-cpu.sh` with `numpy`, `pandas`, and `xgboost==2.1.0` |
| Nsight Systems | `nsys` |
| Nsight Compute | `ncu` |

Real Task1 requires at least one physical GPU. Real Task2 requires two different decimal GPU IDs
in `CUDA_VISIBLE_DEVICES`. If the controller lacks the fixed Megatron interpreter or a GPU, that
is an environment blocker; do not bypass it with `TASK2_SKIP_HARDWARE_CHECK`, synthetic features,
or another fallback.

## Installation and Deployment

Complete this section before running any Task1, Task2, or Task3 command. The setup scripts only
install or verify dependencies omitted from the base runtime; they do not clone the repository,
start a container, or download the external bundle.

### 1. Clone the repository

Run these commands on the host machine:

```bash
git clone --branch sc26-ae-functional --single-branch \
  https://github.com/fwyc0573/sc26-reproduce.git
cd sc26-reproduce
export SC26_AE_REPO="$PWD"
```

`Echo-slowdown` and `megatron-sim-engine` are vendored in this repository. No submodule
initialization is required.

### 2. GPU deployment for the complete Task1 → Task2 → Task3 workflow

On the host machine, pull the evaluator image and mount the cloned repository into the container:

```bash
docker pull fengyicheng/megatron-h800:v1.3-ae

docker run --gpus all --ipc=host --rm -it \
  -v "${SC26_AE_REPO}:/workspace/sc26-reproduce" \
  -w /workspace/sc26-reproduce \
  fengyicheng/megatron-h800:v1.3-ae
```

The `-w` option opens the container in the mounted repository root. Inside the container, verify
the location and install or verify the remaining GPU dependencies:

```bash
test "$PWD" = "/workspace/sc26-reproduce"
GROUPED_GEMM_SOURCE=archive bash SC26-AE/setup-gpu.sh
# Expected: SC26_AE_SETUP_STATUS=verified
```

The setup command validates the fixed Conda, CUDA, Nsight, and grouped-GEMM bindings. It does not
discover or silently replace a missing interpreter or tool. Continue with "Canonical GPU Fresh
workflow" below for the exact Task1, Task2, and Task3 commands.

### 3. CPU-only deployment for pre-baked Task3

No Docker image or GPU is needed for this path. After completing the clone step on the CPU host,
download and extract the functional bundle into a directory outside the Git checkout:

```bash
export SC26_AE_DATA_ROOT="${HOME}/sc26-ae-data"
export BUNDLE_ID="sc26_ae_functional_final_20260723T040001_b2c4376"
export BUNDLE_ARCHIVE="${SC26_AE_DATA_ROOT}/${BUNDLE_ID}.tar.gz"
export PREBAKED_ROOT="${SC26_AE_DATA_ROOT}/${BUNDLE_ID}"
export BUNDLE_URL="https://huggingface.co/datasets/ethanffeng/sc-26-dataset/resolve/main/${BUNDLE_ID}.tar.gz"

mkdir -p "$SC26_AE_DATA_ROOT"
curl --fail --location --continue-at - \
  --output "$BUNDLE_ARCHIVE" \
  "$BUNDLE_URL"

test ! -e "$PREBAKED_ROOT"
tar -xzf "$BUNDLE_ARCHIVE" -C "$SC26_AE_DATA_ROOT"
test -f "$PREBAKED_ROOT/distribution_manifest.json"
```

Then install or verify the remaining CPU-only Python dependencies:

```bash
bash SC26-AE/setup-cpu.sh
# Expected: SC26_AE_CPU_SETUP_STATUS=verified
export CPU_PYTHON="$(command -v python3)"
export PYTHONPATH="$PWD/SC26-AE/.cpu-pydeps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
```

Set `SC26_AE_CPU_PYTHON=/absolute/path/to/python3` to select a different Python 3.9+ base
interpreter, or `SC26_AE_CPU_SITE_DIR=/absolute/path/to/dependencies` to place the dependency
directory elsewhere. Missing commands, vendored sources, `pip`, required imports, an invalid
dependency path, or the exact XGBoost version fail immediately; the script never probes CUDA,
NVML, or Nsight and does not require the system `venv` package. Keep `PREBAKED_ROOT`,
`CPU_PYTHON`, `PYTHONPATH`, and `PYTHONNOUSERSITE` set, then continue with "Canonical CPU-only
prebaked workflow" below.

## Source identity and qualification boundary

The compact archive and historical functional record use these source identities:

| Component | Commit / status |
|-----------|----------------|
| Main repository commit (archive base) | `3b1b51eec0162bd00b694c054dc9527016690c9a` |
| Archived exact functional producer | `c7288c66f0a6c3d0445edc841a6e5982d3b22f09` |
| Echo-slowdown | `1390b4416ded08bc1b9cd0620d329d81d4470bf9` |
| megatron-sim-engine | `51eed0404635632fd52a99b3f372d5830b1d73b4` |
| collective-sim | `6e06e3f5140cd4e2e7c12a35586ebcdc0f410df0` (optional historical backend; not vendored in the AE path) |
| AE container image | `fengyicheng/megatron-h800:v1.3-ae` (immutable digest unresolved; no release qualification) |

The current status is intentionally explicit:

```text
EVIDENCE_CLASS=local_synthetic_not_gpu_qualification
QUICK_TASK3_STATUS=LOCAL_SMOKE_COMPATIBLE_NOT_RELEASE_QUALIFIED
REAL_RUNTIME_EVIDENCE_STATUS=PENDING_H800_QUALIFICATION
CANONICAL_PREBAKED_DISTRIBUTION=NOT_SELECTED
functional-fake-level-AE-ready=YES
AE-ready=NO
release-ready=NO
```

`AE-ready=NO` refers to release/distributed qualification. The functional fake-level workflow is
usable, but it must not be promoted to a release or accuracy claim. The image tag alone is never
an immutable qualification proof; resolve a digest before any future real-worker qualification.

## Canonical GPU Fresh workflow

Use one shared absolute output root for the full Task1/Task2/Task3 chain:

```bash
export AE_OUTPUT_ROOT="$PWD/SC26-AE/output_ae"
```

### Task1: workload tracing

Use a new absolute `AE_OUTPUT_ROOT` for every run. The scripts create traces, memory JSON,
manifests, and markers; Nsight artifacts are created when the corresponding capture flags are
enabled. Real Task1 must set `CAPTURE_NCU=1`; otherwise it fails before workload execution because
Fresh Task3 requires workload-aligned kernel features.

#### GPT-175B dense (eight PP representative ranks)

```bash
SCALE_GPU=0 \
CAPTURE_NSYS=1 \
CAPTURE_NCU=1 \
QUICK=1 \
bash SC26-AE/task1_gpt175b.sh
```

The fixed rank order is:

```text
0,128,256,384,512,640,768,896
```

The GPT source is `examples/update_pretrain_gpt.sh`. It accepts a strictly validated
`FAKE_RANK_ORDER`, so the NCU invocation does not accidentally execute all 1024 fake ranks.
The eight selected ranks provide one representative for each PP stage; TP/DP peers within a stage
repeat the same graph and are skipped to shorten tracing.
The older `examples/update_pretrain_gpt-copy.sh` remains a reference script; the AE wrapper uses
the validated `update_pretrain_gpt.sh` implementation.

#### Qwen3-A3B MoE (32 PP×EP representative ranks)

```bash
SCALE_GPU=0 \
CAPTURE_NSYS=1 \
CAPTURE_NCU=1 \
QUICK=0 \
bash SC26-AE/task1_qwen3_a30b.sh
```

The formal fake-level chain uses `QUICK=0` and the 32-rank order `0,8,16,24,...,248`. This is
the PP×EP representative scope for the 256-rank topology; it avoids duplicating identical TP/DP
graphs while retaining every PP stage and expert-parallel group. The source script is
`examples/qwen3_a3b_moe_scaling_wallclock_scan.sh`.

After a successful Task1 run, the model output contains:

```text
<output>/<model>/task1/runs/<capture_id>/
  runtime/profiler_log/           # eight GPT files; 32 Qwen3 PP×EP files
  runtime/memory_traces_scaling/  # memory JSON files for the selected ranks
  logs/                            # source, rank-timing, and summary logs
  nsys/                            # when CAPTURE_NSYS=1
  ncu/kernel_metric_output.csv    # workload-aligned, global rank 0
  artifact_manifest.json
<output>/<model>/task1/capture_marker.json
```

Fresh Task3 accepts only the model-local `ncu/kernel_metric_output.csv`. A shared Task2 NCU CSV,
synthetic/default kernel feature, manual scaling, or calibration factor is not a substitute.
Each successful Task1 entry prints `TASK1_STATUS=verified`.

### Task2: slowdown dataset and predictor

Task2 **must use exactly two GPUs**. Replace `0,1` with the two different IDs allocated on the
worker:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
REBUILD=1 \
bash SC26-AE/task2_gpt175b.sh

CUDA_VISIBLE_DEVICES=0,1 \
bash SC26-AE/task2_qwen3_a30b.sh
```

The first command creates the shared predictor bundle; the later model entry reuses the same
verified `predictor_run_id`. A successful entry prints `[PASS] Task2 ...`. The wrapper checks:

* exactly two distinct decimal IDs in `CUDA_VISIBLE_DEVICES`;
* the fixed Echo interpreter and two visible CUDA devices;
* NCU collection, slowdown merge, training, save/reload, prediction, and metrics;
* complete `xgb_model.json`, `standard_scaler.json`, source manifest, and checksums.

If only one GPU is available, Task2 must fail. A single-GPU synthetic fixture is not Task2
qualification. Task2 output is written to:

```text
<output>/_shared/task2/runs/<predictor_run_id>/
  training_testing/output/train_dataset.csv
  training_testing/output/xgb_model.json
  training_testing/output/standard_scaler.json
  training_testing/output/prediction/
  metrics.json
  metrics.md
  artifact_manifest.json
<output>/_shared/task2/predictor_marker.json
<output>/<model>/task2/predictor_marker.json
```

The reusable Task2 report preserves these machine-readable fields: `task2_run_all_elapsed_seconds`,
`dataset_row_count`, `validation_mse_by_fold`, `average_validation_mse`, `test_mse`,
`model_reload_max_abs_prediction_delta`, `scaler_feature_count`, `scaler_mean_count`,
`scaler_scale_count`, `scaler_nonzero_scale_count`, and `prediction_sample`.

### Task3: Fresh end-to-end simulation

Run Fresh Task3 only after the corresponding Fresh Task1 and shared Task2 have completed. The
source and execution mode are explicit; the analytical simulator itself may execute on CPU:

```bash
ARTIFACT_SOURCE=fresh \
TASK3_EXECUTION_MODE=real \
SIMULATOR_HARDWARE_TYPE=cpu \
bash SC26-AE/task3_gpt175b.sh

ARTIFACT_SOURCE=fresh \
TASK3_EXECUTION_MODE=real \
SIMULATOR_HARDWARE_TYPE=cpu \
bash SC26-AE/task3_qwen3_a30b.sh
```

The Fresh resolver binds the same chain's:

* Task1 capture marker, SQLite, rank-0 slowdown trace, and rank-0 NCU CSV;
* Task2 predictor marker, `xgb_model.json`, and `standard_scaler.json`;
* source commit, topology, profile, file SHA256, and nested manifests.

Missing, partial, stale, or checksum-mismatched inputs fail fast. The wrapper never switches to a
prebaked source automatically. A successful run emits:

```text
<output>/<model>/task3/runs/<simulation_run_id>/
  report.json
  report.md
  artifact_manifest.json
<output>/<model>/task3/run_marker.json
```

The report includes `rank0_step_time_ms`, forward/backward/optimizer scheduled sums, and
simulator load/execution/wall-clock values. These values demonstrate workflow output; they are not
distributed-accuracy claims for this task.

The exact report fields are `rank0_step_time_ms`, `rank0_forward_step_duration_sum_ms`,
`rank0_backward_step_duration_sum_ms`, `rank0_optimizer_step_duration_sum_ms`,
`rank0_comp_plus_comm_diagnostic_ms`, `simulator_load_time_s`, `simulator_execution_time_s`, and
`simulator_wall_clock_s`.
Each successful Fresh entry prints `[PASS] Task3 model=... artifact_source=fresh ...`.

## Canonical CPU-only prebaked workflow

### For AE reviewers: run Task3 from the downloaded external bundle

If you received an external functional bundle (a directory such as
`sc26_ae_functional_final_<timestamp>_<commit>` containing `distribution_manifest.json` and
`bundles/{gpt175b,qwen3_a30b,shared_task2}/`), you can run the end-to-end Task3 simulation on a
CPU-only machine without any GPU. The bundle is a pure data package: it carries the Task1 traces
and the Task2 dataset/predictor weights, and it intentionally contains no shell scripts. All
entry-point scripts come from this repository.

Complete "Installation and Deployment → CPU-only deployment for pre-baked Task3" first. Keep
`PREBAKED_ROOT`, `CPU_PYTHON`, `PYTHONPATH`, and `PYTHONNOUSERSITE` from that setup, then run:

```bash
# 1. Point temporary storage at a disk-backed scratch directory
export TMPDIR=/path/to/scratch TEMP=/path/to/scratch TMP=/path/to/scratch

# 2. (Optional) verify the bundle's integrity before running
"$CPU_PYTHON" SC26-AE/tools/package_prebaked.py verify-functional \
  --repo-root "$PWD" \
  --prebaked-root "$PREBAKED_ROOT"
# Expected: DISTRIBUTION_STATUS=verified

# 3. Run CPU-only Task3 for both models
export AE_OUTPUT_ROOT=/path/to/scratch/sc26_ae_output

ARTIFACT_SOURCE=prebaked \
TASK3_EXECUTION_MODE=synthetic \
TASK3_ALLOW_FUNCTIONAL_PREBAKED=1 \
SIMULATOR_HARDWARE_TYPE=cpu \
TASK3_META_PYTHON="$CPU_PYTHON" \
TASK3_SIMULATOR_PYTHON="$CPU_PYTHON" \
bash SC26-AE/task3_gpt175b.sh

ARTIFACT_SOURCE=prebaked \
TASK3_EXECUTION_MODE=synthetic \
TASK3_ALLOW_FUNCTIONAL_PREBAKED=1 \
SIMULATOR_HARDWARE_TYPE=cpu \
TASK3_META_PYTHON="$CPU_PYTHON" \
TASK3_SIMULATOR_PYTHON="$CPU_PYTHON" \
bash SC26-AE/task3_qwen3_a30b.sh
```

Each run ends with a `[PASS] Task3 model=... artifact_source=prebaked` line and writes
`report.json`, `report.md`, and `artifact_manifest.json` under
`$AE_OUTPUT_ROOT/<model>/task3/runs/<simulation_run_id>/`, plus `run_marker.json` at
`$AE_OUTPUT_ROOT/<model>/task3/run_marker.json`. As a rough guide on one CPU controller, the GPT-175B simulation
finishes in a few minutes, while the Qwen3-A3B simulation takes roughly 20 minutes
(`simulator_execution_time_s` around 1000-1250 s); do not interrupt it early.

The rest of this section documents how a bundle producer builds and verifies such a distribution.

### Building and verifying a functional distribution

After the real Fresh Task3 chains are closed, create a functional distribution from the real
artifacts:

```bash
python3 SC26-AE/tools/package_prebaked.py build-functional \
  --repo-root "$PWD" \
  --output-root <fresh-output-root> \
  --staging-root <new-functional-bundle-root> \
  --distribution-id <distribution-id> \
  --result-json <result-json>

python3 SC26-AE/tools/package_prebaked.py verify-functional \
  --repo-root "$PWD" \
  --prebaked-root <functional-bundle-root>
```

`build-functional` packages only `gpt175b`, `qwen3_a30b`, and `shared_task2`. It checks GPT's eight
representative ranks, Qwen3-A3B's 32 PP×EP representative ranks, and an independent rank-0 NCU
CSV for each model.
The bundle evidence class is fixed to:

```text
functional_prebaked_not_release_qualified
```

Use a functional bundle only with explicit opt-in and CPU/synthetic execution. The exact run
commands are listed in "For AE reviewers: run Task3 from the distributed external bundle" above;
the same commands apply to a locally built bundle by pointing `PREBAKED_ROOT` at the staging root.
Use disk-backed scratch storage rather than a memory-backed temporary directory for
`TMPDIR`/`TEMP`/`TMP` and `AE_OUTPUT_ROOT`; if
`python3 -c 'import xgboost; print(xgboost.__version__)'` does not print `2.1.0`, follow
the container's CPU environment setup and install exactly `xgboost==2.1.0`; do not substitute a
different interpreter or package version.

The functional path must also emit report, manifest, and marker files. These outputs prove fake-
level workflow wiring only; they do not become H800, Fresh, or release qualification.

The packager validates bundle structure, dataset/predictor completeness, and file checksums, and
checks that the bundle's Echo-slowdown and megatron-sim-engine upstream identities match the
`.source_commit` files and the current vendored subtree identities in
`SC26-AE/vendored_source_manifest.tsv`. It does not require the checkout to equal the bundle's recorded producer commit.
Each generated distribution also records `vendored_source_trees`; `verify-functional` compares
those tree identities with the current checkout, so changing vendored bytes while leaving
`.source_commit` unchanged cannot silently reuse an old bundle.
The production CLI remains strict about evidence classes and never promotes local/synthetic
artifacts to release evidence; this functional command is intentionally a CPU-only usability path.
There is no automatic fresh-to-prebaked fallback: select
`ARTIFACT_SOURCE=fresh` or `ARTIFACT_SOURCE=prebaked` explicitly. A missing kernel follows the
documented exact-match, unique-alias, or `missing_skip` policy; it does not trigger Task2 rerun.
The functional package is a local/synthetic distribution, not a release package.

## Fail-fast troubleshooting

* Missing fixed interpreter, GPU, Nsight tool, manifest, marker, or checksum: stop and report the
  root cause; do not switch interpreters or fabricate evidence.
* One visible GPU for Task2: stop; Task2 requires two distinct physical GPU IDs.
* A missing Task3 kernel: use exact match, one unambiguous alias, or `missing_skip` baseline;
  do not recollect the predictor dataset.
* A source-identity mismatch (`Echo-slowdown` or `megatron-sim-engine`): switch to the canonical
  `sc26-ae-functional` branch and verify both `.source_commit` files and
  `SC26-AE/vendored_source_manifest.tsv`; the bundle only depends on these two vendored components,
  not on the outer commit.

`collective-sim` is optional background infrastructure for historical simulator work. The formal
fake-level AE path explicitly uses the analytical backend and does not silently fall back to
`collective-sim`.

## Validation commands (current checkout)

These checks do not require a distributed run and do not make an accuracy claim:

```bash
bash -n \
  examples/update_pretrain_gpt.sh \
  SC26-AE/lib/task1_trace.sh \
  SC26-AE/lib/task2_echo.sh \
  SC26-AE/lib/task3_simulation.sh \
  SC26-AE/task1_gpt175b.sh SC26-AE/task1_qwen3_a30b.sh \
  SC26-AE/task2_gpt175b.sh SC26-AE/task2_qwen3_a30b.sh \
  SC26-AE/task3_gpt175b.sh SC26-AE/task3_qwen3_a30b.sh

PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest -q \
  tests/unit/test_sc26_ae_package_prebaked.py

bash tests/integration/test_sc26_ae_task1_contracts.sh
bash tests/integration/test_sc26_ae_task3_functional_prebaked.sh
bash tests/integration/test_sc26_ae_task3_contract.sh
bash tests/e2e/test_sc26_ae_task3_prebaked_cpu.sh
```

Current fake-level results are: package unit `41 passed`; Task1 contract `PASS_COUNT=46`;
functional Task3 `PASS_COUNT=5` (one successful GPT and one successful Qwen3-A3B chain);
Task3 contract `PASS_COUNT=11`; and prebaked CPU regression `2/2` public model workflows. Fixture
numbers such as rank0 step time validate report schema and simulator output only.

## Real Fresh and clean-clone closeout order

Before claiming the **functional fake-level AE workflow** is ready, execute the following sequence:

1. Complete GPT Task1 on the reviewed worker (eight traces plus rank-0 NCU).
2. Complete Qwen3-A3B Task1 on the reviewed worker (32 PP×EP traces plus rank-0 NCU).
3. Complete Task2 with `CUDA_VISIBLE_DEVICES=<gpu0>,<gpu1>` and exactly two GPUs.
4. Run GPT and Qwen3-A3B Fresh Task3 and retain report, manifest, and marker for each.
5. Only after both Fresh Task3 chains close, build and verify the real functional distribution.
6. Run CPU-only Task3 with that real bundle and recheck reports, manifests, markers, and checksums.
7. Re-run the minimal fake-level matrix from a clean commit/clean clone and save the final report.

For a compact-archive integrity gate, run:

```bash
bash tests/unit/test_sc26_ae_evidence_integrity.sh
```

If the controller lacks the fixed interpreter, GPU, or Nsight tool, record the environment blocker
and stop the real chain. Do not relabel old partial output, synthetic fixtures, or a shared Task2
CSV as Fresh evidence.

The sequence above is a functional reproducibility gate only. It does not establish distributed
accuracy, paper-number fidelity, or release qualification; `release-ready` remains `NO` in this
scope.
