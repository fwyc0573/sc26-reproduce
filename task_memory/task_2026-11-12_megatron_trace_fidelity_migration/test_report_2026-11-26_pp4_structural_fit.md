# Test report, 2026-11-26: the four-stage context-parallel capture runs on eight H800 without running out of memory

| Date | Change |
| --- | --- |
| 2026-11-26 | First record. The structural capture of the four-stage context-parallel-2 case on real hardware, its memory peaks, and its exchange geometry against prediction. |
| 2026-11-26 | Added the memory screen's own measurement children for both cases: board peaks, the measured card capacity, the corrected prediction error, and a per-stage decomposition of peak memory. |
| 2026-11-26 | Added the rung's terminal state: 29 jobs succeeded, 8 of 8 distributed children fit, 16 of 16 strict children unverified, published verdict `unverified`, 28-layer rung not prepared. |
| 2026-11-27 | Corrected the staged-receive figure in the verification limit from 6 GiB to 3 GiB per rank-step for this geometry. |

## What this settles and what it does not

This settles the question the user asked when they authorized changing the parallel configuration and
submitting at a larger scale: **the hijacked Megatron-Core v0.20.0 runs the chosen four-stage
context-parallel geometry on eight real H800 cards, completes every training iteration, and comes
nowhere near the card limit.** The peak is 41,618 MiB against 81,920 MiB, which is 50.8% of a card.

It does not produce the formal fit verdict for the memory screen. That verdict needs the screen's own
measurement children — timing-off, native profiled and strict single-GPU replay, each twice on each
pipeline stage. The two distributed modes have since reported and are recorded in the section "The
screen's own measurement children" below; the strict mode fails for a reason unrelated to memory,
recorded as I003 in `issues.md`. The structural capture is ordinary native training with tracing, so
its peak is real evidence about the geometry, but the strict replay mode preloads operands and that
mode is still unmeasured.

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

**Two refinements to that comparison, added the same day once the screen's own children reported.**

First, the comparison above is against maximum *reserved*, while the prediction is an estimate of the
whole device footprint. Board usage is larger than reserved, because it includes the CUDA context and
the communication library's buffers: on the control case the screen measured board peak 3,210 MiB
above reserved peak. The prediction should therefore be judged against a board peak, which this
capture does not report, so the honest statement is that the prediction is high by **at most** 9,086
MiB and the remaining gap will be about 3 GiB smaller once the experiment case's board peak is
measured. The direction of the error does not change.

Second, the prediction's own parameter arithmetic is confirmed exactly. The table in
`requirements.md` puts this geometry's stage-0 parameters at 1,837,531,136, and the gradient bucket
all-reduce traced on ranks 0 and 1 carries 1,837,531,136 float32 elements. The predicted and measured
counts are equal, so the overestimate comes from the scaled-state term, not from the parameter count.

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

## The screen's own measurement children

The screen ran both cases of the full-depth rung: the control at context parallelism 1 on four cards
and the experiment at context parallelism 2 on eight. Each case has two timing-off and two
native-profiled distributed children. Every one of the eight completed both iterations with an empty
observer error list and reported `verdict: fit`.

**Card capacity as measured.** The observer reads the card's own total through `nvidia-smi`, and every
child reports **81,559 MiB**. That is 361 MiB below the nominal 81,920 MiB used earlier in this report.
Percentages in this section use the measured figure. No conclusion above changes: the structural
capture's 41,618 MiB is 51.0% of the measured capacity instead of 50.8% of the nominal one.

Figures are MiB, for the heaviest sampled rank, which is the first pipeline stage in both cases.

| Case | Mode | Repetitions | allocated peak | reserved peak | board peak | share of card |
|---|---|---:|---:|---:|---:|---:|
| control, context parallelism 1 | timing-off | 2 | 49,745 | 50,960 | 54,169 | 66.4% |
| control, context parallelism 1 | native profiled | 2 | 49,745 | 50,960 | 54,197 | 66.5% |
| experiment, context parallelism 2 | timing-off | 2 | 40,920 | 41,528 | 44,937 | 55.1% |
| experiment, context parallelism 2 | native profiled | 2 | 40,920 | 41,528 | **44,965** | **55.1%** |

Passing condition: the larger of board peak and reserved peak at or below the card's capacity on every
sampled rank. **PASS** for all eight children. The binding figure for the geometry this task exists to
support is **44,965 MiB, leaving 36,594 MiB of headroom**. The control case is the heavier of the two
at 54,197 MiB, leaving 27,362 MiB, because each of its ranks holds the full 4,096-token sequence
where a context-parallel rank holds half.

**Repeatability.** Allocated and reserved peaks are identical across both repetitions of both modes in
both cases. Board peak is identical across the two repetitions of a mode in the control case, and the
profiled mode sits a constant 28 MiB above timing-off in both cases.

**The prediction, against its honest comparand.** The pre-measurement prediction for the experiment
case was 50,704 MiB of device footprint, and the measured board peak is 44,965 MiB. Absolute error
**5,739 MiB**, relative error **12.8%** of the measured value, prediction **high**. This replaces the
earlier "at most 9,086 MiB" bound, and it lands where the refinement above said it would: 9,086 less
the measured 3,437 MiB between reserved and board is 5,649.

**One measurement limit.** Board peak is a sampled maximum, so it is a lower bound on the true peak,
whereas the allocator's reserved peak is exact. The measured step lasts about half a second and the
sampler obtained four to six readings per rank on four cards but only one or two on eight. One
experiment child shows it: the first timing-off repetition read 44,337 MiB on a single sample, 600 MiB
below its sibling's 44,937. With 36 GiB of headroom this cannot change the verdict, but on a rung that
fits narrowly it could, so a tight fit should be judged on reserved peak plus the measured
reserved-to-board gap of about 3,440 MiB rather than on the sampled board figure alone.

**Which ranks are sampled.** The screen samples one registered rank per pipeline stage — ranks 0, 2, 4
and 7 at context parallelism 2 — which is by design, the same ranks the strict mode replays. The
structural capture reported all eight ranks and found the two members of a context-parallel pair
within 92 MiB of each other, so the unsampled members are not expected to differ materially.

### Where the peak comes from

Having both cases at the same depth makes the peak decomposable, because the two differ only in tokens
held per rank: 4,096 against 2,048. The parameters each stage owns are identical in both, as the equal
gradient-bucket element counts in `issues.md` I001 confirm.

| Pipeline stage | Peak allocated, 4,096 tokens | Peak allocated, 2,048 tokens | Difference | MiB per token | Implied steady state | Measured steady state | Error |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 49,745 | 40,920 | 8,825 | 4.309 | 32,095 | 31,967.72 | +0.40% |
| 1 | 41,453 | 34,830 | 6,623 | 3.234 | 28,207 | 28,103.69 | +0.37% |
| 2 | 37,096 | 32,652 | 4,444 | 2.170 | 28,208 | 28,103.69 | +0.37% |
| 3 | 37,836 | 34,986 | 2,850 | 1.392 | 32,136 | 32,175.83 | −0.12% |

"Implied steady state" extrapolates the two measured peaks linearly to zero tokens. "Measured steady
state" is the allocated figure the structural capture reported after an iteration, taken from a
different job. They agree to within 0.40% on every stage. **Observed:** the two peaks per stage and the
steady state. **Inferred:** that peak memory above the steady state is linear in tokens per rank — an
inference from two points per stage, checked by the independently measured intercept, which is one
real constraint per stage and not a proof of linearity at other lengths.

The per-token cost falls with pipeline depth in the ratio 1.986 : 1.490 : 1 across stages 0, 1 and 2.
That is 4 : 3 : 2 to within 0.7%, which is the number of microbatches a one-forward-one-backward
schedule keeps in flight on each stage. Dividing through gives **1.077, 1.078 and 1.085 MiB per token
per in-flight microbatch** for an eight-layer stage, a spread of 0.71%, or about 0.135 MiB per token
per layer. The last stage costs more per token, 1.392, which is consistent with it also holding the
vocabulary-sized loss head; that attribution is an inference and was not isolated.

**Why this matters for the task.** It gives the fit ladder a rule that can be checked instead of an
estimate: peak allocated is the stage's steady state plus about 1.08 MiB for every token, in-flight
microbatch and eight layers it holds. It also locates the earlier prediction's error in the term that
scales with sequence length, which is where the comparison above already placed it. It is a memory
rule only, and nothing here is a claim about timing fidelity.

## Consequence for the ladder

The shallow 28-layer rung exists to be tried when the full-depth rung does not fit. At 55.1% of a card
for the experiment case and 66.5% for the control, the full-depth rung fits with a margin far larger
than the difference four fewer layers would make, so the second rung is not needed for memory.

**The formal rung verdict is a separate matter.** The screen requires every repetition of every mode
to fit, and the strict single-GPU replay mode produced no memory evidence at all: all of its children
fail before measuring anything, for a reason unrelated to memory (I003 in `issues.md`). The screen
therefore closes each case as `unverified` rather than `fit`. That is the correct reading of an
incomplete measurement, and it should not be mistaken for a memory result: the eight distributed
children are the memory evidence, and they all fit.

**Terminal state of the rung.** The launcher exited normally at 2026-11-26T20:06:47Z after 29 jobs,
every one `Succeeded` with no restarts. The published receipt `long_fit_pilot2.json` holds one rung at
depth 32 with verdict `unverified`, and each case receipt lists 2 timing-off `fit`, 2 native profiled
`fit` and 8 strict `unverified` children with no straddle. The 28-layer rung was not prepared.

| Check | Expected | Actual | Verdict |
|---|---|---|---|
| Distributed children fit, both cases | 8 of 8 `fit` | 8 of 8 `fit` | PASS |
| Strict children fit, both cases | 16 of 16 `fit` | 0 of 16; all `unverified`, return code 1, no memory observation | FAIL, harness (I003) |
| A harness fault is not reported as a memory verdict | `unverified`, never `nonfit` | `unverified` on all 16 | PASS |
| Healthy work continues past a harness fault | launcher proceeds to the second case | proceeded, measured all four of its distributed children | PASS |
| Ladder does not advance on an unverified rung | 28-layer rung not prepared | one rung in the receipt | PASS |
| Rung verdict | `fit` | `unverified` | NOT MET |

**Verification limit.** Strict single-GPU replay preloads recorded operands onto the card, and that
mode's memory at this geometry is still unmeasured. The pre-measurement concern was that preloading
could exceed what native training uses. The distributed peaks leave 27 to 36 GiB free. The staged
context-parallel receives at this four-stage geometry are 96 transfers of 32 MiB, which is 3 GiB per
rank-step (the 6 GiB in an earlier version of this paragraph was the two-stage figure of 192
transfers, corrected 2026-11-27 on review `c08c7635` finding F005). That 3 GiB is one component of a
strict replay's footprint and not its total peak, so a strict overflow is not expected, but it is an
inference until the strict children run.
