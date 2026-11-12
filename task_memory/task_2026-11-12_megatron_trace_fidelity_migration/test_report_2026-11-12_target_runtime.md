# Pinned Target Runtime Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded consistent CUDA13/TE build, pinned source imports, and actual H800 kernel validation. |

## Runtime and Commands

Target source core_v0.20.0 /685fb8bd970185e9ac3283fe32a5d6667bf4b268 remains fixed. It is extracted at /data/ycfeng/tmp/megatron-target-685fb8b; source identity is in target_source.json. Candidate runtime /data/ycfeng/envs/megatron-core020-cu130: Python3.12.13, Torch2.11.0+cu130, cuDNN9.19.0.56, TE core/cu13/Torch2.20.2. Exact installed distributions are in target_runtime_packages.json.

```bash
/usr/bin/python3 /data/ycfeng/tmp/megatron-build-target-te-cu130.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-target-runtime-1112a-launch.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-inspect-active-recovery.py
```

The TE build uses its supported NVTE_BUILD_USE_NVIDIA_WHEELS=1, CUDA_HOME pointing to the environment's nvidia/cu13 tree, explicit cuDNN/CURAND/NVRTC library paths, MAX_JOBS4, SM90, and CUDA13.0.88 nvcc/crt/nvvm plus matching CCCL. Combined Torch/CUDA/NCCL/cuDNN preprocessing passed. Build64070 exited0; transformer_engine_torch-2.20.2-cp312-cp312-linux_x86_64.whl SHA2564ec48f0c0b161269613a95630445b953a7b865f88506999c8edf572c183e774b. Build log: /data/ycfeng/tmp/megatron-target-te-torch-build-cu130-cccl.log.

Earlier CUDA12 builds first lacked headers; the supported wheel include mechanism eliminated them, then exposed the actual TE static assertion cuDNN>=9.12. Torch2.6/cu124 pins9.1; Torch2.10 pins9.10. The new consistent combination satisfies that assertion. CUDA13's missing CCCL nv/target was repaired on the CPU host before the successful build. Original errors/candidates remain preserved; no vendor assertion/source was bypassed.

## Results and Limits

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| CPU extension import | Torch and TE Torch load | Python3.12.13/Torch2.11/cu130/TE2.20.2, CXX11 ABI=True | PASS |
| Exact target imports | Core, GPT, MoE, training from fixed source | All five modules import from target_source | PASS CPU and GPU |
| GPU runtime | CUDA13 on actual H800 | Host570.124.06; loaded local NVIDIA libcuda.so.580.178.04 compatibility library | PASS on this node |
| Torch FP16/BF16 GEMM | Every output64 | Both exact | PASS; error0 |
| TE Linear FP16/BF16 | Output64, input grad16, weight grad8 | Both exact | PASS; error0 |
| TE GroupedLinear FP16/BF16 | Two experts/four tokens each; output64, input grad16, weight grad4 | Both exact | PASS; error0 |
| Target complete dense/MoE model | Native configured forward/backward/optimizer | Not run | PENDING |
| Migrated capture and timing | Agreed B matrix/5/10/3 | Not run | PENDING |

Job exp-1112-211837-709477, one H800/codesign, creator i-fengyicheng, common-parent local NFS100.96.128.195:/data/ycfeng:/data/ycfeng, Succeeded, exit0/restart0. Worker shell explicitly selects actual project PYTHONPATH and mounted absolute interpreter. Compatibility prefix /data/ycfeng/envs/cuda-compat-13-0-580.178.04/usr/local/cuda-13.0/compat is prepended before imports, along with the runtime NVIDIA libraries, preserving inherited LD_LIBRARY_PATH/NCCL. No worker installation occurs. Full argv/library paths are in target_runtime_gpu_1112a_submission.json; loaded libraries/UUID/arithmetic are in target_runtime_gpu_1112a.json.

CPU-only command and import output are in /data/ycfeng/tmp/megatron-target-cpu-probe-command.json and target_runtime_cpu.json. The warnings for optional absl.logging and experimental Mimo configs did not block these modules; no warning suppression or unrelated dependency replacement was added.

PyPI TE2.20.2 is distinct from the target development source pin2.20.2+44f31bbe. These tests qualify the inspected ordinary Linear/GroupedLinear paths and imports, not all dev-only APIs, attention kernels, complete model training, or other nodes/drivers. Model and migration qualification remain required. Runtime arithmetic relative error is0 for nonzero references and undefined for zero reference elements; there is no timing prediction here.
