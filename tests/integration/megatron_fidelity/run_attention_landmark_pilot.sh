#!/usr/bin/env bash
# Run the declared slots sequentially on the same isolated GPU/CPU allocation for this rank.
set -euo pipefail
plan=$(realpath "${1:?plan.json}"); rank=${2:?logical rank}; dest=${3:?fresh output root}
H=$(cd "$(dirname "$0")" && pwd); W=$(cd "$H/../../.." && pwd)
M=/data/ycfeng/tmp/megatron-target-685fb8b
E=/data/ycfeng/envs/megatron-core020-cu130; P=$E/bin/python
compat=/data/ycfeng/envs/cuda-compat-13-0-580.178.04/usr/local/cuda-13.0/compat
libs=$E/lib/python3.12/site-packages/nvidia
export PYTHONPATH="$M:$W/megatron-sim-engine:$W" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$compat:$libs/cusparselt/lib:$libs/cu13/lib:$libs/nvshmem/lib:$libs/nccl/lib:$libs/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export NVRTC_PATH="$libs/cu13/lib" CURAND_PATH="$libs/cu13/lib" CUDNN_PATH="$libs/cudnn/lib"
export PATH="$E/bin:/data/ycfeng/envs/cpython-3.12.13-linux-x86_64-gnu/bin:$PATH" TRITON_LIBCUDA_PATH="$compat"
export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29501}
unset NCCL_DEBUG_FILE
TMPDIR=$(mktemp -d /data/ycfeng/tmp/attention-replay.XXXXXXXX)
export TMPDIR TRITON_CACHE_DIR="$TMPDIR/triton" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
mkdir -p "$dest"; mkdir "$dest/rank$rank"
cd "$M"
PYTHONPATH="$H:$PYTHONPATH" "$P" -B - "$plan" "$rank" > "$TMPDIR/slots" <<'PY'
import sys
from pathlib import Path
from attention_elapsed_plan import read_plan, require
from target_timing_cases import get_case
p,_=read_plan(Path(sys.argv[1])); rank=int(sys.argv[2]); require(rank in p['ranks'],'rank not in plan')
c=get_case(p['case']).operand_window(p['pilot_steps'])
for l in p['launches']:
    if l['rank']==rank:
        print(l['slot'], l['purpose'], c.name, c.native_directory(), c.evidence()['qualification'], p['measured'][0], c.pilot_steps or 'full', p['gate']['connections'], p['gate']['cpu_threads'],sep='\t')
PY
while IFS=$'\t' read -r slot purpose case_name native qualification warmup window connections threads; do
    export CUDA_DEVICE_MAX_CONNECTIONS="$connections" OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
    args=(); if [[ $window != full ]]; then args+=(--pilot-steps "$window"); fi
    "$P" -B -u "$H/target_dense_fake_work.py" --case "$case_name" --target-source "$M" --rank "$rank" \
        --native-directory "$native" --qualification-report "$qualification" --warmup-steps "$warmup" "${args[@]}" \
        --attention-plan "$plan" --attention-slot "$slot" --attention-replay "$purpose" --timing-mode on \
        --output-directory "$dest/rank$rank/$slot" > "$dest/rank$rank/$slot.log" 2>&1
done < "$TMPDIR/slots"
