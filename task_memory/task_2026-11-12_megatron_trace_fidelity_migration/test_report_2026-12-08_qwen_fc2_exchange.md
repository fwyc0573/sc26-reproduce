# Ticket 10: Qwen exchange and FC2 gradient inputs

| Date | Modification History |
| --- | --- |
| 2026-12-08 | Compared the two native operand slots, replayed the selected exchange and exercised immediate and deferred TE weight gradients on CPU. |

For rank 0, step 5, microbatch 7, layer 4, the local slice of EP `[0,1]` exchange 321 feeds two parameters in the same FC2 grouped GEMM and the same 55-member expert DDP `[0,2]` bucket 0. Expert 15 takes 21 local rows and zero remote rows. Expert 10 takes 19 local and 217 remote rows. Both consume the exchange return; only expert 10 of these two slots demonstrates a remote **value** dependency. Neither result identifies a device wait, the last arriving parameter, or a native all-reduce launch time.

| Check | Expected and observed | Result |
| --- | --- | --- |
| Native row reconstruction | `[337:356]` and `[1003:1220]` in the receive tensor form expert 10; its 236×1024 BF16 gradient SHA starts `924870f1`, with 222,175 nonzero remote elements. The 21×1024 local control starts `18b3abc9`. Reordering all 1,236 rows reproduced the independent native snapshot SHA `22dad265…`. | PASS |
| Two-process CPU Gloo | Of 336 ordered group calls (288 all-to-all, 48 gather), only call 321 was marked. Both raw rank-0 operands matched. The pinned `_AllToAll` mapping ran with a peer send reconstructed from the receive suffix. Other ordinals test order only. Wrong split and post-call mutation were rejected; aliases were restored. | PASS |
| Native TE 2.20.2 dispatch | Both split and grouped-tensor wgrad paths, immediate and deferred: each marked exactly one actual `NT` invocation, compared both operand hashes, excluded the other layer and matched all 16 CPU weight gradients. Deferred work was observed at computation, after enqueue. TE dispatch, output-gradient formatting and queue are native; input matrices and matrix multiplication are CPU fixtures. | PASS |
| DDP regression | Same output bytes as the prior 55-member CPU autograd fixture. | PASS |

Full digests and raw observations are in `qwen_ep_bucket_20261208_{fc2_operands,exchange_cpu,fc2_cpu}.json`. The 4,630,821-byte source collective is bound by SHA `e5245a667467cd0e14b40a80adbb2d9b86132c2acc09a961dde5377e4f08e890`; the manifest SHA is `df5dbcf34c24af4f9968bca8e0ada4924cf01e5e519819c60f916fa6e150fa1b`.

Reproduction on the CPU host (Python 3.12.13, Torch 2.11.0+cu130), with fresh output paths:

```bash
W=/data/ycfeng/sc26-reproduce/.worktrees
R=task_memory/task_2026-11-12_megatron_trace_fidelity_migration
T=$W/trace-fidelity-cp2-consolidation/$R
O=$W/phase-m-overlap-clock
D=$O/tests/integration/megatron_fidelity
E=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-r0/execution
PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python
export TMPDIR=$E CUDA_VISIBLE_DEVICES='' PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=/data/ycfeng/tmp/megatron-target-685fb8b:$D
cd "$D"
ssh -o BatchMode=yes shai-ycfeng 'OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python3 -' < "$E/wgrad-identity.py" > "$E/wgrad-identity.check.json"
# read-slices.py consumes the retained wgrad-identity.json beside the original collective.
"$PY" -B "$E/read-slices.py" "$E" "$E/fc2-origin.check.json" "$T/qwen_ep_bucket_20261208_rank0_step5.json"
"$PY" -B -m torch.distributed.run --standalone --nproc-per-node=2 probe_qwen_ep_exchange.py --bucket-evidence "$T/qwen_ep_bucket_20261208_rank0_step5.json" --manifest "$E/qwen-ep-manifest.json" --operands "$E/qwen-collective321.pt" --output "$E/gloo.check.json"
"$PY" -B probe_qwen_fc2_wgrad.py --bucket-evidence "$T/qwen_ep_bucket_20261208_rank0_step5.json" --collective "$E/qwen-collective321.pt" --fc2-operands "$O/$R/qwen_ep_bucket_20261208_fc2_operands.json" --output "$E/te.check.json"
"$PY" -B probe_qwen_autograd_bucket.py --bucket-evidence "$T/qwen_ep_bucket_20261208_rank0_step5.json" --output "$E/autograd.check.json"
cmp "$E/autograd-regression.json" "$T/qwen_ep_bucket_20261208_autograd_cpu.json"
```

The original CPU outputs are the three JSON attachments and `$E/{te-actual-operands,autograd-regression}.json`; the `.check` names above allow reproduction without replacing them. Earlier TE fixture errors were a missing parent in the test module tree and TE's CUDA-only disposal in the CPU double; local traces `te-dispatch{,2}.log`. No Qwen allocation, hardware timing or formal comparison was performed.
