# Review request: which evidence may select the forward-lane policy of `dense_te_cp2` when a peer's tensor arrives late

Report language: English. Design and evidence review; a decision is needed, not a code audit. Do not
edit any file except your report. Review the fixed state `7352cd5` of branch
`trace-fidelity-cp2-simulator`; an implementation task edits the working tree in parallel, so read
sources through Git objects (`git show 7352cd5:<path>`), not the working files.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`.
`T` = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`,
`H` = `tests/integration/megatron_fidelity`, `E` = `megatron-sim-engine/src/core`,
`L` = `/data/ycfeng/tmp/cp2-pilot-20261125`.

## Background

Megatron-Core v0.20.0, case `dense_te_cp2` (four ranks, pipeline parallel 2, context parallel 2,
`p2p`, Transformer Engine 2.20.2, BF16, H800, `CUDA_DEVICE_MAX_CONNECTIONS=1`). Ticket
`T/tickets/03-cp2-operands-qualified-and-compared.md`. Your review `0cc4bf8d`
(`T/codex-review-0cc4bf8d-68d7-4103-ab7c-1c5161392e45/review.md`) found the case host-bound and
asked, in F004, that the forward lanes be composed serially in issue order when the measured regime
qualifies, and that early and delayed peer release be tested.

F004 is implemented in `7352cd5` (report
`T/codex-implement-c783f587-d316-47c8-9f64-b877f404ec39/implementation.md`, read it in full).
`E/context_attention.py` now has three named policies:

- `independent-streams` (structural default);
- `serial-in-issue-order/queue-held`: the rank's forward lane work runs strictly in issue order
  (`setup, partial.0, partial.1, correction.0, correction.1`); if `partial.1` waits for the peer's
  tensor, the already issued local `correction.0` waits behind it;
- `serial-in-issue-order/ready-stream`: one unit of lane work at a time, but a unit whose inputs
  are ready may run while an earlier issued unit still waits for the peer.

With an early peer release the two serial policies give the same schedule. They differ only when
the peer's tensor arrives after the local partial has finished (model fixture: join at 18 ms vs
16 ms for a release at 12 ms). In the four-rank native run the peer rank's timing is not controlled,
so the late case can occur, and the choice affects the 10% step-time comparison.

## What the existing evidence can and cannot say

- In the one-GPU replay of ranks 0 and 3 the peer's tensor is a recorded operand copied by the
  replay itself. All 128 measured first drains contain `cudaStreamWaitEvent` on the issuing thread,
  and the copy had completed 330 to 778 µs before the drain was entered. The wait is therefore
  never outstanding; the replay shows issue order but not behaviour under a late peer.
- Pinned Transformer Engine source
  (`/data/ycfeng/envs/megatron-core020-cu130/lib/python3.12/site-packages/transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py`,
  lines 1905 to 1942, 2141 to 2148, 2244 to 2247): in each sweep, inside
  `with torch.cuda.stream(flash_attn_streams[i % 2])`, the previous exchange's requests are waited
  (`req.wait()`), then `flash_attn_p2p_communicate` posts the next exchange
  (`torch.distributed.batch_isend_irecv`), then the partial attention runs.
- An earlier generic probe on this device and setting showed that kernels launched on different
  streams executed strictly in launch order.

## The implementer's proposed control and the lead's concern

The implementer specified (not run) a one-GPU control: at the first drain, replace the readiness
event by one that also depends on a host-signalled gate on a separate stream; open it early in one
arm and 10 ms late in the other; add a sham with a disconnected token. Correction finishing before
the release selects `ready-stream`; a correction held until after the released remote partial
selects `queue-held`.

The lead doubts that this control answers the native question:

1. The control makes the consumer stream wait on a **CUDA event**. Natively the dependency is an
   **NCCL receive**: `batch_isend_irecv` launches NCCL's send/receive kernels at post time on
   NCCL's stream, and `req.wait()` is a host-side wait on that work. Under
   `CUDA_DEVICE_MAX_CONNECTIONS=1` with launch-order execution, an NCCL receive kernel that spins
   until the peer sends may occupy the device from the **post**, not from the wait. Then local work
   launched after the post (the local partial itself, not only the correction) could be held until
   the peer sends. That is a fourth behaviour that neither serial policy describes, and a
   stream-event gate cannot reveal it.
2. Conversely, if `req.wait()` blocks the issuing host thread until the receive completes, nothing
   later is even issued, which again is not what a stream-enqueued event wait tests.

The alternative the lead sees: a short native four-rank run under `nsys` with NVTX (4 H800, a few
steps, **not** one of the matched acceptance cells), read only for structure: per forward
invocation, the interval occupied by the NCCL send/receive kernels, the host `req.wait()` interval,
and the launch, start and end of the local partial and corrections around it. This is direct
evidence of the native mechanism. The ticket's rule is that prices are frozen independently of the
native acceptance cells and that nothing is calibrated to native step time.

## Questions

1. Is the lead's concern correct for this stack (PyTorch `ProcessGroupNCCL` point-to-point
   `isend`/`irecv` as used by `batch_isend_irecv`, NCCL as pinned in the environment, one device
   connection)? State from the pinned sources what `req.wait()` does (host block, stream
   synchronize, or event wait) and on which stream the send/receive kernels are launched. Cite
   file and line.
2. Which evidence should select the policy: (a) the one-GPU gated control, (b) a short native
   diagnostic profile read for structure only, (c) both, or (d) something else (for example a
   two-process one-GPU-per-process micro-probe of `batch_isend_irecv` with a deliberately late
   sender)? Give the minimal decisive experiment, what is recorded, and the decision rule for each
   outcome, including the outcome "held from the post".
3. Does using a native diagnostic profile to select a **structural policy** (not a price) break the
   independence the ticket requires between frozen budgets and native acceptance cells? If it is
   admissible, state the conditions (separate run, steps, what may and may not be read from it,
   how it is bound in the budget artifact). If it is not, say what replaces it.
4. If the native mechanism is "held from the post" or "host blocks at the wait", what is the
   smallest change to the graph in `E/context_attention.py` that represents it (a dependency of
   which node on which transfer event), and does the existing `ForwardLanes` set need a member or
   is it an edge of the attention strategy independent of the lane policy?
5. Ordering with the work already queued: the fifteen-step recording and its qualification finish
   now; next are four full-window strict replays (one H800 each, about 65 minutes) and the
   elapsed-time price pilot (one H800, about 30 minutes). Should the policy evidence be collected
   before the four-rank diagnostic and price replays, or can it run in parallel without risking a
   repeat of them?

## Report

Verdict on the lead's concern; a recommended evidence plan with decision rules; findings with
severity and file:line evidence; what you verified and what you could not.
