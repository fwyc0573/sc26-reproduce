# Ticket 09: Dense strict diagnostic execution

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Reconciled the four-rank milestone review with receipts and the separate rank-zero clocks. |
| 2026-12-08 | Recomputed receipt digests and distinct host, container and scheduled intervals. |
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

## Rank 0: observed strict completion

`exp-1208-201041-270841` (UID `1aed0f14-7d65-426b-8871-c137ee4853e3`), gpu-h800-0235.host.platform.shaipower.com: platform and replica Succeeded, container exit 0/restart 0, source freeze released. The same-UID report, summary and journal matched and all 15 strict ordinals passed against the qualified native inputs. The three cloud originals were reopened, hashed and checked with `strict_verdict`; full paths and identities are in `phase_m_allocation_measurement_dense_20261208host1r0_rank0_strict_verified.json`.

| Original | Bytes | SHA-256 |
| --- | ---: | --- |
| `log` | 141759 | `1e27d472374f2481e0870a19f334886594da76550b2aa881463f521ddd1976bd` |
| `rank_business` | 11780 | `6c920127f08c94ef4e77eb7d1097c7f6acd63de2fc00b3995b0bbb7750f3809d` |
| `audit` | 8246555 | `e2fd6592f62fda9cc013e2d88f6f1177422ec1d64cd9b2c64ab3bf67560ca51d` |

Container 2156.000 s; worker entry through final summary 2155.262549 s; container window minus worker 0.737451 s (platform timestamps have limited precision). Disjoint recorded worker spans: worker_entry 0.233190 s; plan_and_owner_check 4.535031 s; publication 0.002024 s; worker_preflight 0.315010 s; publication 0.001767 s; child 2148.338169 s; validation 0.293703 s; publication 0.002398 s; publication 0.001888 s; source_recheck 0.827304 s; publication 0.002278 s. Gaps within the worker: 0.709786 s. The aggregate completion span is not added to the nested work. Watchdog Running observation 2152.172 s; container-based usage 35.933 GPU-min and 287.467 CPU-core-min. The complete directory contained 3 files, 8400094 logical bytes at final read; maximum sampled size 141759 bytes. No matched native step, formal bound or accuracy result.

AGY success-milestone review `dense-rank0-strict` returned exit 0; stdout 26298 bytes, preserved at `/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-peers/dense-rank0-strict.review`. A nonempty review still requires executor verification of cited findings. No implied independent acceptance.

Post-review readback: frozen `canonical_sha256` and `_summary_digest` plus SHA-256 of the stored plan/business/submission/summary bytes; original receipts and PodScheduled timestamp. See `phase_m_allocation_measurement_dense_20261208host1r0_rank0_strict_receipt_clocks.json`. PASS: 192 s scheduled before container start, 2,348 s scheduled through finish, watchdog 3.8275613 s shorter than the container interval. `receipt_evidence.evidence(plan, submission, business, validation_summary, verified)` in `/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-peers/receipt_evidence.py`; same subsequent peer check registered in their independent `verify.py`. No historical receipt rewritten.

## Rank 1: observed strict completion

`exp-1208-205212-020761` (UID `544691eb-e795-4723-87bf-1818327e9f7f`), gpu-h800-0235.host.platform.shaipower.com: platform and replica Succeeded, container exit 0/restart 0, source freeze released. The same-UID report, summary and journal matched and all 15 strict ordinals passed against the qualified native inputs. The three cloud originals were reopened, hashed and checked with `strict_verdict`; full paths and identities are in `phase_m_allocation_measurement_dense_20261208host1r1_rank1_strict_verified.json`.

| Original | Bytes | SHA-256 |
| --- | ---: | --- |
| `log` | 5494 | `29718030aaac74b9fa9e17baab5a2ad962e37a50726b31f0d84418539eb3c18b` |
| `rank_business` | 11780 | `babb2086c749cc751bc2209279e6fabf3443f61099a81f566b12da9550f911ed` |
| `audit` | 8246555 | `e56992041596897153ba5c9a76814bc790594b2822a7325e77b548d3be73e6e1` |

Container 2119.000 s; worker entry through final summary 2118.284247 s; container window minus worker 0.715753 s (platform timestamps have limited precision). Disjoint recorded worker spans: worker_entry 0.241630 s; plan_and_owner_check 4.720915 s; publication 0.002095 s; worker_preflight 0.257774 s; publication 0.001850 s; child 2111.510127 s; validation 0.306557 s; publication 0.010818 s; publication 0.046792 s; source_recheck 0.968572 s; publication 0.002421 s. Gaps within the worker: 0.214697 s. The aggregate completion span is not added to the nested work. Watchdog Running observation 2116.428 s; container-based usage 35.317 GPU-min and 282.533 CPU-core-min. The complete directory contained 3 files, 8263829 logical bytes at final read; maximum sampled size 8263829 bytes. No matched native step, formal bound or accuracy result.

## Rank 2: observed strict completion

`exp-1208-205423-484656` (UID `67afa166-7e8d-4d8d-bdf0-fcfd314608b8`), gpu-h800-0582.host.platform.shaipower.com: platform and replica Succeeded, container exit 0/restart 0, source freeze released. The same-UID report, summary and journal matched and all 15 strict ordinals passed against the qualified native inputs. The three cloud originals were reopened, hashed and checked with `strict_verdict`; full paths and identities are in `phase_m_allocation_measurement_dense_20261208host1r2_rank2_strict_verified.json`.

| Original | Bytes | SHA-256 |
| --- | ---: | --- |
| `log` | 24071 | `2114e576be015b920ae7294097a672dc1d22123abeb055e51de627df239bbc91` |
| `rank_business` | 11780 | `bf0ecc1775c45b69520f6aec691decd735f15c781df78c2ccf4b1b2344d90ff9` |
| `audit` | 8295511 | `b47e2d54569454ff20f57325fe272a60d9f7367979ebe3a453d56df6528d6580` |

Container 2287.000 s; worker entry through final summary 2286.806304 s; container window minus worker 0.193696 s (platform timestamps have limited precision). Disjoint recorded worker spans: worker_entry 0.237958 s; plan_and_owner_check 3.474417 s; publication 0.002241 s; worker_preflight 0.242186 s; publication 0.001846 s; child 2281.099545 s; validation 0.315495 s; publication 0.002602 s; publication 0.011437 s; source_recheck 1.123102 s; publication 0.002471 s. Gaps within the worker: 0.293003 s. The aggregate completion span is not added to the nested work. Watchdog Running observation 2283.121 s; container-based usage 38.117 GPU-min and 304.933 CPU-core-min. The complete directory contained 3 files, 8331362 logical bytes at final read; maximum sampled size 8331362 bytes. No matched native step, formal bound or accuracy result.

## Rank 3: observed strict completion

`exp-1208-205636-335423` (UID `eb78163b-e96a-4245-a481-12c3550fa1e7`), gpu-h800-0157.host.platform.shaipower.com: platform and replica Succeeded, container exit 0/restart 0, source freeze released. The same-UID report, summary and journal matched and all 15 strict ordinals passed against the qualified native inputs. The three cloud originals were reopened, hashed and checked with `strict_verdict`; full paths and identities are in `phase_m_allocation_measurement_dense_20261208host1r3_rank3_strict_verified.json`.

| Original | Bytes | SHA-256 |
| --- | ---: | --- |
| `log` | 6841 | `5ed1683d0ecb28fdcd7acbc7e17afcf813d616872381721064325d2ed2485032` |
| `rank_business` | 11780 | `1cbbeef50fc086da6a2ffa9be147ab290938f63b5c7f71dde17d8e952df252f7` |
| `audit` | 8295511 | `411ccff0d4f3e2298aa48d1d5c07d7221f0dc6fbc2ffb324215aa330c1b97313` |

Container 2261.000 s; worker entry through final summary 2260.039148 s; container window minus worker 0.960852 s (platform timestamps have limited precision). Disjoint recorded worker spans: worker_entry 0.238151 s; plan_and_owner_check 3.904733 s; publication 0.002661 s; worker_preflight 0.191419 s; publication 0.002280 s; child 2254.086605 s; validation 0.326219 s; publication 0.002534 s; publication 0.002088 s; source_recheck 1.023544 s; publication 0.002393 s. Gaps within the worker: 0.256521 s. The aggregate completion span is not added to the nested work. Watchdog Running observation 2259.048 s; container-based usage 37.683 GPU-min and 301.467 CPU-core-min. The complete directory contained 3 files, 8314132 logical bytes at final read; maximum sampled size 5558 bytes. No matched native step, formal bound or accuracy result.

AGY success-milestone review `dense-four-strict` returned exit 0; stdout 37076 bytes, preserved at `/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/strict-peers/dense-four-strict.review`. A nonempty review still requires executor verification of cited findings. No implied independent acceptance.

## Four-rank independent milestone review

AGY Gemini 4 Carbon Medium, exit 0. Verbatim review: `validation_2026-12-08_phase_m/20261208_dense_strict_milestone_review.txt`. The reviewer inspected recorded evidence, without reopening cloud files. The original independent executor did reopen the twelve files. The operational PASS and formal exclusion stand. One factual correction: the matched Dense native arguments specify TP=1, PP=2; for four ranks DP=2. The review's TP=2, DP=1 and abbreviated personal cloud path are not the source of configuration or artifact identity; use the actual plan and verified paths.

| Rank | Observed Running tail (s) | Container (s) | Maximum polled cloud bytes | Final directory bytes |
| --- | ---: | ---: | ---: | ---: |
| 0 | 2152.172 | 2156 | 141,759 | 8,400,094 |
| 1 | 2116.428 | 2119 | 8,263,829 | 8,263,829 |
| 2 | 2283.121 | 2287 | 8,331,362 | 8,331,362 |
| 3 | 2259.048 | 2261 | 5,558 | 8,314,132 |

P1/P3: none of the observed tails or polled sizes is a proven upper bound. Future readbacks take the maximum including the terminal read; this still does not measure between-poll spikes. P2: rank zero already has a separate `phase_m_allocation_measurement_dense_20261208host1r0_rank0_strict_receipt_clocks.json`; its raw submission SHA matches. Keep raw file and canonical JSON digests distinct. P4: this diagnostic did not verify a residual policy or establish an extra finite-value scan; these are not conclusions of its strict value comparison. No rerun.
