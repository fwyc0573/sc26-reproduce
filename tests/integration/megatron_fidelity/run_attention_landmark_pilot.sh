#!/usr/bin/env bash
# Worker command for the released two-step operands, in their original checkout and H800 image.
set -euo pipefail
umask 022
W=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator
H=$W/tests/integration/megatron_fidelity
T=$W/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
M=/data/ycfeng/tmp/megatron-target-685fb8b
E=/data/ycfeng/envs/megatron-core020-cu130
P=$E/bin/python
C=/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112
N=$C/target_dense_te_cp2_native_inputs_20261125cp2inputs_pilot2
Q=$T/target_dense_te_cp2_operands_20261125cp2operands_pilot2.json
D=${1:-$C/target_dense_te_cp2_pilot2_elapsed_20261126}
compat=/data/ycfeng/envs/cuda-compat-13-0-580.178.04/usr/local/cuda-13.0/compat
libs=$E/lib/python3.12/site-packages/nvidia
export PYTHONPATH="$M:$W/megatron-sim-engine:$W" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$compat:$libs/cusparselt/lib:$libs/cu13/lib:$libs/nvshmem/lib:$libs/nccl/lib:$libs/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NVRTC_PATH="$libs/cu13/lib" CURAND_PATH="$libs/cu13/lib" CUDNN_PATH="$libs/cudnn/lib"
export PATH="$E/bin:/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin:$PATH" TRITON_LIBCUDA_PATH="$compat"
export CUDA_DEVICE_MAX_CONNECTIONS=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29501 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
unset NCCL_DEBUG_FILE
TMPDIR=$(mktemp -d /tmp/attention-landmarks.XXXXXXXX)
export TMPDIR TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
mkdir "$D"
cd "$M"
for rank in 3 0; do
    mkdir "$D/rank$rank"
    purposes=(landmarks marker-free)
    if [[ $rank == 0 ]]; then purposes=(marker-free landmarks); fi
    for purpose in "${purposes[@]}"; do
        "$P" -B -u "$H/target_dense_fake_work.py" --case dense_te_cp2 --rank "$rank" --target-source "$M" \
            --native-directory "$N" --qualification-report "$Q" --pilot-steps 2 --warmup-steps 1 \
            --timing-mode on --attention-replay "$purpose" --output-directory "$D/rank$rank/$purpose" \
            > "$D/rank$rank/$purpose.log" 2>&1
    done
done
cd "$W"
for rank in 3 0; do
    dir=$D/rank$rank
    CUDA_VISIBLE_DEVICES= "$P" -B "$H/report_attention_landmarks.py" --intrusion \
        "$dir/landmarks/business.json" "$dir/marker-free/business.json" > "$dir/intrusion.json"
    CUDA_VISIBLE_DEVICES= "$P" -B "$H/report_attention_landmarks.py" --conservation \
        "$dir/landmarks/attention-landmarks.json" "$dir/landmarks/business.json" > "$dir/conservation.json"
done
