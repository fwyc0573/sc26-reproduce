# Ticket 09: Dense strict diagnostic execution

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Registered and submitted the exact rank 0 plan; checked placement and prepared the other comparable rank plans. |

Rank 0 has started. Its terminal, child verdict, three original artifacts, validation summary and journal must all agree before calling this a successful observation. No formal time bound or numerical acceptance follows from a start.

| Check | Expected / actual |
| --- | --- |
| Frozen budget | PASS: `66fd064`, plan `6fb726d0a9e87f0f8e4615a817ef6358a73ddcaee723c6eff4e28fad0ef5a40a`, registry digest `3b4eaf8cb106cd98644d4b6c7af30efb00cdad3268358ca530c176c853462b14`, 1,773 source pins. Five output paths and the new personal cloud marker were vacant. One eligible attempt; no automatic replacement. |
| Original inputs | PASS: rechecked native business and rank audit SHA, initialization size/mtime and 60/60 receive file sizes. Qualification covers all original payloads; this submission did not rehash the initialization. |
| Current admission and placement | PASS: 0 + 1 / 8 at SDK preview; `exp-1208-201041-270841`, UID `1aed0f14-7d65-426b-8871-c137ee4853e3`, creator `i-fengyicheng`, selected `gpu-h800-0235.host.platform.shaipower.com`. Both requests and limits 1 GPU, 8 CPU, 128000 MiB. Actual NFS `100.96.128.195:/data/ycfeng:/data/ycfeng` and personal JuiceFS mounted. Worker `nvidia-smi` returned `NVIDIA H800`, UUID `GPU-36101ada-402a-a5b7-797a-daa608bc5ac7`, driver `570.124.06`. |
| Runtime controls | First external Running observation `2026-12-08T12:14:00.525774+00:00`; sample total logical regular-file bytes under the entire exclusive marker including root NCCL output. Stop on 105 minutes, 16 GiB or inability to track; monitoring and platform shutdown can overshoot. |
| Comparable plans | PASS, CPU: rebuilt rank 1 and prepared ranks 2 and 3. The same plan contract, resource shape, protocol, qualification and 1,773 sources matched; strict command differs only by rank and output directory. No other job was submitted at this checkpoint. |

Host `kun-workspace-vgen2`, local Python 3.10.6; SDK venv `/data/ycfeng/tmp/stepmind-env/bin/python`, worker Python 3.12.13. Execution directory `E=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-r0/execution`, launcher `L=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/fit-executor/launch.bash`, frozen project `F=/data/ycfeng/sc26-reproduce/.worktrees/phase-m-dense-fit-release`. Exact commands:

```sh
PYTHONPATH="$F/tests/integration/megatron_fidelity" python3 -B "$E/register.py"
bash "$E/start.bash"
PYTHONPATH="$F/tests/integration/megatron_fidelity" python3 -B "$E/prepare-peers.py"
bash "$E/verify-after.bash"
```

`start.bash` starts the independent byte/identity monitor through `$L` and calls `$L "$E/preflight.py"` once; the latter refreshes both personal cloud reads, rebuilds the native plan, calls `require_staged_budget` in a fresh interpreter, serializes the SDK shape and calls the native `execute`. `verify-after.bash` waits for both exit codes before any original-readback verdict. Raw monitoring and launcher logs are in `$E`. `phase_m_allocation_measurement_dense_20261208host1r0_rank0_strict_start.json` contains the independently read inputs, frozen peer plan digests and live worker evidence.
