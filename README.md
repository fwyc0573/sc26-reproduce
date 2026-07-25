# SC'26 Artifact Evaluation

## Docker Image

```
fengyicheng/megatron-h800:v1.3-ae
```

The image contains two fixed Conda environments:
- `megatron_env`: Python 3.9.18, PyTorch 2.1.2, CUDA 12.1 (Task 1 and Task 3)
- `echo_slowdown`: Python 3.10.20, PyTorch 2.1.2+cu121, XGBoost (Task 2)
- Nsight Systems 2024.4.2 and Nsight Compute 2024.3.2 (kernel profiling)

## Pre-baked Dataset

For CPU-only Task 3 (no GPU required), download the functional bundle:

- **URL:** <https://huggingface.co/datasets/ethanffeng/sc-26-dataset>
- **File:** `sc26_ae_functional_final_20260723T040001_b2c4376.tar.gz`

For the CPU-only path, only `python3` with `numpy`, `pandas`, and `xgboost==2.1.0` is required.

## Repository Structure

| Directory / File                                          | Purpose                                                                                                                                                                                          |
| --------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `megatron/`                                               | Modified Megatron with `fake*` parameters for per-rank sequential tracing. Produces accurate per-rank workload profiles (computation timing, communication metadata). Corresponds to **Task 1**. |
| `Echo-slowdown/`                                          | Kernel slowdown data collection and predictor training module. Corresponds to **Task 2**.                                                                                                        |
| `mg_scheduling/`                                          | Builds pipeline-parallel (PP) schedule plans. Used together with Task 1 tracing workloads.                                                                                                       |
| `megatron-sim-engine/`                                    | Simulator engine. Defines dependency models, constructs a global timeline from tracing workloads and the slowdown predictor, and produces simulated step time plus fine-grained metrics.         |
| `SC26-AE/`                                                | AE automation scripts and environment setup (see below).                                                                                                                                         |
| External pre-baked bundle (download separately; not stored in Git) | `sc26_ae_functional_final_20260723T040001_b2c4376.tar.gz`, containing tracing workloads, the kernel slowdown dataset, and predictor weights for CPU-only end-to-end simulation.                   |

## SC26-AE Directory

- **`SC26-AE/setup-gpu.sh`** — Verifies the fixed GPU worker runtime and installs the selected `grouped-gemm` source for Task 1/Task 2/Fresh execution.
- **`SC26-AE/setup-cpu.sh`** — Creates and verifies an isolated CPU-only Python dependency directory for prebaked Task 3 without requiring root or `python3-venv`.
- **`SC26-AE/`** — Contains automation scripts for Task 1 through Task 3.

## Quick Start

1. **Environment setup** — Run `GROUPED_GEMM_SOURCE=archive bash SC26-AE/setup-gpu.sh` on a GPU worker, or `bash SC26-AE/setup-cpu.sh` on a CPU-only Task 3 host.
2. **Using pre-baked data** — Extract the tarball to skip Task 1 & 2 and run the simulator (Task 3) directly on CPU.
3. **Canonical commands (required)** — Before running any task, open [`SC26-AE/README.md`](SC26-AE/README.md). It is the canonical operator guide for the exact GPU Task 1 → Task 2 → Task 3 commands, the CPU-only pre-baked Task 3 commands, required environment variables, and output paths.
