# Target Native Fake Backend CPU Prerequisite

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Recorded original lifecycle failure, corrected four-rank backend/API probe, and exact native NaN-control values. |

Target is `core_v0.20.0` / `685fb8bd970185e9ac3283fe32a5d6667bf4b268`. Interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python 3.12.13 / Torch 2.11.0+cu130. Exact commands:

```bash
bash /data/ycfeng/tmp/megatron-target-fake-backend-probe-1115fx.sh
bash /data/ycfeng/tmp/megatron-target-fake-backend-probe-1115fy.sh
```

Scripts are `/data/ycfeng/tmp/megatron-target-fake-backend-probe-1115fx.py` and corresponding `1115fy.py`. Original owner 5002 exited 1 with `args is not initialized.`: the probe cleared native global args before native `get_embedding_ranks` consumed them. Corrected probe retains args for the native callback lifetime and updates rank for each initialized fake process group.

Expected: each of four logical ranks constructs actual native Torch fake groups, uses target-imported native coalescing and batched P2P, returns waitable native handles, and retains local tensors. Actual owner 49381 exited 0; all four ranks pass, each with two coalesced reductions and two P2P calls. DP members are [0,1]/[2,3] and PP members [0,2]/[1,3]. `target_fake_backend_cpu_1115fy.json` preserves the actual result; the red report/log remain retained.

Observed NaN controls are native=False, fake admission=False, restored=False. Inspected target `arguments.py:1114` disables checks for fp16 dynamic loss scaling when `loss_scale` is unset; `--initial-loss-scale 128` does not set fixed loss scale. `arguments.py:1750` independently disables checks for fake groups. The target fake adapter must restore the matched native value before constructing configs. This case verifies False preservation; it does not verify the True restoration case. Any earlier continuation summary saying the matched value is True is corrected by this actual report and source evidence.

This is a CPU backend/group/API prerequisite. Native CUDA reductions, original operands, strict fake state, collective launch recording and coarse timing remain unfinished. No quantitative timing acceptance follows from this probe.
