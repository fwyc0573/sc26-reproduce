# Test report, 2026-11-26: the four-stage context-parallel capture runs on eight H800 without running out of memory

| Date | Change |
| --- | --- |
| 2026-11-26 | First record. The structural capture of the four-stage context-parallel-2 case on real hardware, its memory peaks, and its exchange geometry against prediction. |

## What this settles and what it does not

This settles the question the user asked when they authorized changing the parallel configuration and
submitting at a larger scale: **the hijacked Megatron-Core v0.20.0 runs the chosen four-stage
context-parallel geometry on eight real H800 cards, completes every training iteration, and comes
nowhere near the card limit.** The peak is 41,618 MiB against 81,920 MiB, which is 50.8% of a card.

It does not produce the formal fit verdict for the memory screen. That verdict needs the screen's own
measurement children — timing-off, native profiled and strict single-GPU replay, each twice on each
pipeline stage — which were still running when this report was written. The structural capture is
ordinary native training with tracing, so its peak is real evidence about the geometry, but the strict
replay mode preloads operands and the profiled mode adds instrumentation, and neither is measured
here.

## Environment and commands

- Job `exp-1127-014331-902793`, created 2026-11-26T17:43:31Z, training finished 17:50:06Z.
- Node `gpu-h800-0501.host.platform.shaipower.com`, one replica, eight H800, zero restarts, container
  exit code 0, live phase `Succeeded`.
- Worker: Python 3.12.13, torch 2.11.0+cu130. Pinned target
  `/data/ycfeng/tmp/megatron-target-685fb8b` at commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268`.
- Submitted by the authorized launcher on the host, through the StepMind Python `RJobBackend` with
  `STEPMIND_BACKEND=rjob` and `i-fengyicheng` personal credentials:

```
submit_fit_screen.py --execute --validator-seconds 1800 \
  --prepare-missing-wire /data/ycfeng/tmp/cp2-pp4-wire-1126
```

- The preceding dry run, which created nothing:
  `submit_target_overlap_operands.py --case dense_te_cp2_s4096_pp4 --capture-exchanges
  --cpu-qualification <screen-v4 qualification> --dry-run`.
- Worker log retrieved to `/data/ycfeng/tmp/cp2-pp4-gpu-1126/native_structural.log`.

## Geometry actually resolved on the worker

Read from the rank sample reports, not from the request: world size 8, tensor parallel 1,
**pipeline parallel 4**, expert parallel 1, context parallel 2, data parallel 1, Transformer Engine
implementation, sequence parallelism off, bf16. Model 32 layers, hidden size 4,096, feed-forward
hidden size 16,384, 32 attention heads, sequence length 4,096, micro-batch 1, global batch 4, 15
training iterations. Context attention: `cp_comm_type` `p2p`, 32 query groups, 128 key/value
channels. Transformer block active parameters 6.44 billion; most loaded shard 1.8205 billion; four
in-flight microbatches.

## Memory, expected against actual

Passing condition: every rank's peak below 81,920 MiB with no typed out-of-memory error. **Units:**
the target's reporter at `megatron/training/utils/common_utils.py:405-420` divides by 1024 squared
while labelling its output `memory (MB)`, so every figure below is MiB and an 80 GiB card is 81,920.

| Rank | Pipeline stage | allocated | max allocated | max reserved | share of card |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 31,967.72 | 40,920.88 | 41,526 | 50.7% |
| 1 | 0 | 31,967.72 | 40,920.88 | **41,618** | **50.8%** |
| 2 | 1 | 28,103.69 | 34,830.50 | 35,156 | 42.9% |
| 3 | 1 | 28,103.69 | 34,830.50 | 35,152 | 42.9% |
| 4 | 2 | 28,103.69 | 32,652.24 | 32,978 | 40.3% |
| 5 | 2 | 28,103.69 | 32,652.24 | 32,894 | 40.2% |
| 6 | 3 | 32,175.83 | 34,986.16 | 35,536 | 43.4% |
| 7 | 3 | 32,175.83 | 34,986.16 | 35,540 | 43.4% |

All figures are after the second iteration, which is where the reporter samples. **PASS.** The
binding rank is 1, at 41,618 MiB reserved, leaving 40,302 MiB of headroom. The first pipeline stage
is the heaviest, as expected from four in-flight microbatches held at the deepest point of the
schedule; the two ranks of a context-parallel pair agree to within 92 MiB, which is allocator noise,
not a structural difference.

**Against the lead's pre-measurement prediction of 50,704 MiB:** absolute error **9,086 MiB**,
relative error **21.8%** of the measured value, and the prediction was **high**, which is the safe
direction for a spending decision. The prediction was arithmetic on short-case figures, so an
overestimate of this size is within what that method can be trusted to deliver; it is not a
simulator fidelity result and no fidelity claim follows from it.

**No out-of-memory error of any kind.** A search of the whole worker log for out-of-memory text,
`OutOfMemoryError` and CUDA error text returned zero matches, and the container exited 0 with no
restarts. **PASS.**

## Exchange geometry, predicted against measured

The registry predicts the context-parallel traffic from the frozen configuration alone. The worker
measured it.

| Quantity | Predicted from the registry | Measured on the worker | Verdict |
|---|---:|---:|---|
| Context-parallel receives per rank-step | 96 | 96 | PASS |
| Matched transfers per step, all eight ranks | 768 | 768 | PASS |
| Bytes per transfer | 33,554,432 | 33,554,432 | PASS |
| Bytes per step, all eight ranks | 25,769,803,776 (24 GiB exactly) | 25,769,803,776 | PASS |
| Rank-steps captured | 120 | 120 | PASS |

The 96 follows from three receives per layer-microbatch times four microbatches times eight layers
per pipeline stage, and the rank sample confirms the eight invocations per `forward_step` directly.
Each is an `isend`/`irecv` pair issued through `batch_isend_irecv` on the `cp` group with
`group_ranks [0, 1]`, carrying `[16777216]` bf16 elements.

Independently, `send_forward` carries shape `[2048, 1, 4096]`. The sequence is 4,096 and the
context-parallel degree is 2, so the pipeline payload is correctly half the sequence. This is the
check that the hijack's view of the pipeline agrees with the context-parallel split rather than
silently sending a full-sequence tensor.

## Other checks

| Check | Expected | Actual | Verdict |
|---|---|---|---|
| Dry run creates nothing | task directory listing unchanged | byte-identical before and after | PASS |
| GPU admission | no blockers, request within the free pool | `blockers []`, no excluded nodes, 0 of 39 known jobs active, 8 requested against limit 8 | PASS |
| Submitted configuration identity | sha256 of the frozen four-stage context-parallel-2 32-layer configuration | `configuration_sha256` `51510be7b360d0bd…` | PASS |
| Source hashes | unchanged across the run | `source_hashes_unchanged` true, 1,842 sources | PASS |
| Mount source and image | this host's NFS export, the pinned company image | `source_mount_verified` true, `image_verified` true, `100.96.128.195:/data/ycfeng` | PASS |
| Cloud writes confined | under `/mnt/codesign-exp/ycfeng` | output directory and all eight rank traces under that prefix | PASS |
| Training completed | 15 of 15 iterations | all 15 logged, 531–555 ms each, `[after training is done]` at 17:50:06 | PASS |
| Host wire gate after the capture | passes | `passed` true, 120 native, 120 strict, 120 timed, 120 timing-off steps | PASS |
| Transport | RDMA rather than sockets | **NOT OBSERVABLE** — the log carries no NCCL transport lines, because NCCL debug output was not enabled for this job | — |

## Observations against inferences

Observed: the per-rank memory figures, the completion of all 15 iterations, the transfer counts and
byte totals, the resolved configuration, the terminal phase and exit codes, and the gate verdicts.

Inferred: that the screen's three measurement modes will also fit. The structural capture's peak
leaves 40,302 MiB, which is a large margin, but strict replay preloads operands and profiling adds
instrumentation, and neither has been measured at this geometry. The screen measures them, so the
inference is not relied upon.

Not measured here: allocator variability between repetitions of one mode, transport price at 32 MiB
on the real topology, store throughput, and anything about simulator fidelity. The capture's own
receipt states its scope as context-parallel launch endpoints and dense bucket membership, with no
operand qualification or timing claim, and `qualified_native_operands` is false by design.

## Consequence for the ladder

The shallow 28-layer rung exists to be tried when the full-depth rung does not fit. At 50.8% of a
card the full-depth rung fits with a margin far larger than the difference four fewer layers would
make, so on this evidence the second rung is not expected to be needed, and the launcher's own rung
loop stops before preparing it. The 28-layer rung stays registered and published; it is simply not
reached.
