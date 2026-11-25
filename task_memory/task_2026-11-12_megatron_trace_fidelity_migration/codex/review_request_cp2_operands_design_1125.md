# Design review: qualifying context-parallel operands for one-GPU replay (ticket 03, first half)

## What I want from you

A **design discussion before implementation**, not a defect review. Ticket 03 must make the one-GPU
replay of the two-rank context-parallel case (`dense_te_cp2`) do the same arithmetic as the native
four-GPU run, so that its compute timings mean something. I propose a design below. For each of the
seven questions, say whether you agree, what you would change and why, and name the evidence (file
and lines) behind your answer. Where I state a fact, verify it. Where I state a preference, argue
with it if the code says otherwise.

Finish with: (a) a verdict on the design — `sound`, `sound_with_changes` (list them) or `rework`;
(b) the checks that must pass on CPU before any GPU is spent; (c) the order of GPU runs you would
use and what each one proves.

Do not modify any file. No GPU, cloud or external action. Do not paste Transformer Engine source
into your answer; cite file and line and describe the behaviour in your own words.

## Context

- Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator` (read-only for
  you). A separate implementer is currently correcting simulator files under `megatron-sim-engine/`
  and a few harness files; that is unrelated to this request. Read the harness at HEAD.
- Pinned target: Megatron-Core 0.20.0 at `/data/ycfeng/tmp/megatron-target-685fb8b`. Environment:
  `/data/ycfeng/envs/megatron-core020-cu130` (Transformer Engine 2.20.2; its context-parallel
  attention is `transformer_engine/pytorch/attention/dot_product_attention/context_parallel.py`).
- Task directory `T = task_memory/task_2026-11-12_megatron_trace_fidelity_migration`. Read
  `T/tickets/03-cp2-operands-qualified-and-compared.md` (criteria and the compute-budget decisions
  already adopted), `T/design_context_parallel.md` (capture contract, ring structure, the section
  "The compute reference"), and `T/test_report_2026-11-25_dense_te_cp2_exchange_capture.md` (what
  the native four-H800 capture contained: batched form only, 256 forward and 512 backward sends of
  2 MiB per step).
- Case: `dense_te_cp2` in `tests/integration/megatron_fidelity/target_timing_cases.py` — world 4,
  tensor 1, pipeline 2, context 2, `p2p`, BF16, sequence 256, 32 layers, four microbatches, fifteen
  iterations. Its one-rank-per-stage control `dense_te_cp1` is in the same registry.

## How operand qualification works today (verify)

All under `tests/integration/megatron_fidelity/`.

1. **Native operand run** (`capture_target_native.py --audit-work`, timing mode off):
   `target_work_audit.NativeWorkAudit` patches the training step, `forward_step`, `backward_step`
   and `get_batch`, saves each rank's initial state, every pipeline receive (tensor file and
   identity) and, through `target_reduction_capture.capture_native_reductions` and
   `dense_reduction_replay.DenseReductionCapture`, every all-reduce input (tensor file) and output
   identity. This diagnostic waits for asynchronous reductions before reading outputs; it is never
   timed. `validate_configuration` (line 149) refuses any context-parallel size other than one.
2. **CPU qualification** (`qualify_target_dense_operands.py`): checks the initial states, rebuilds
   every reduction from its participants' inputs and compares with every participant's recorded
   output, and checks that each pipeline receive equals the peer's recorded send.
3. **One-GPU replay** (`target_dense_fake_work.py`, Torch `fake` backend, one logical rank per
   GPU): `target_dense_replay.replay_pipeline_inputs` fills each pipeline receive buffer in place
   from the native file after checking its identity; reductions are rebuilt from the local operand
   plus the recorded peer operand. Without a timing mode the run is the strict state replay
   (`compare_work`: batches, pipeline boundaries, gradients, optimizer state, weights, RNG per
   step). With a timing mode, the coarse capture is installed and replay copies run inside
   `CMD.replay_io_range` (`megatron/profiler/cmd.py:315`), which removes them from the enclosing
   command's elapsed time.

Context-parallel exchanges have no equivalent. Measured on CPU: on a `fake` backend subgroup,
`isend`, `irecv` and `batch_isend_irecv` return completed handles and leave the receive buffer
untouched (`/data/ycfeng/tmp/cp2-operand-design-1125/fake_p2p_probe.py`). So in replay every
key/value block and gradient block a rank "receives" from its context-parallel peer would be
whatever the buffer held before.

## Proposed design

**A. Native recording (operand run only).** Observe `batch_isend_irecv` on the context-parallel
group inside `forward_step` and `backward_step`. Identify each endpoint exactly as the launch
records do — step, pass, microbatch, attention invocation, round, source rank, destination rank —
reusing the capture's derivation (`megatron/profiler/core020_capture.py:49`, `exchange_parent`)
instead of writing a second one. After the native post returns, the diagnostic waits on the
returned requests, then stores each sent tensor with its identity and each received buffer's
identity. A direct (unbatched) `isend`/`irecv` on this group is refused in the operand run: the
registered case takes the batched branch on H800 (observed), and an immediate wait on a lone send
could deadlock.

**B. CPU qualification.** Per step and directed transfer: the sender's stored tensor has the
identity the receiver recorded after completion; the inventory equals the ring inventory of the
registered case (rounds per pass, bytes, peers); no stored operand is unreferenced; files are
unchanged since recording.

**C. Replay on one GPU.** Wrap the same primitives on the fake context-parallel group. Let the fake
post run (completed handle, buffer untouched), then fill each receive buffer **in place**, inside
the replay input/output range, from the peer's qualified sent tensor with the same identity. The
tensors of one step are preloaded to the device before the step, outside any timed command, so the
work inside the parent is a device-side copy. In the strict state replay (no timing) also compare
every locally sent tensor's identity with this rank's native record, so a divergence is reported at
the first exchange it reaches, naming rank and exchange. In timed runs check only count, shape,
dtype and order. At the end of each parent and step, every native exchange of this rank must have
been consumed exactly once.

**D. Admission.** `validate_configuration` compares against the registered case instead of the
hard-coded context-parallel size of one; a context-parallel size above one is admitted only for a
registered case and only with recording A active. Rank and case choices of the replay entry come
from the registry.

**E. Compute budgets (second half of the ticket; I want your view now because it constrains A–C).**
In the fake replay both the post and the wait of every exchange are Python-visible events (the
handle is `FakeWork`). A diagnostic replay, separate from the timing window, marks these events and
attributes GPU activity to the segments they delimit, per rank, pass and invocation: parent entry
to the first post; between the post and the wait of a round (work that natively overlaps the
transfer); after a wait until the next post (work that depends on the received block); between
invocations; after the last invocation. The simulator's attention graph takes its node costs from
pooled medians of these segments. No native parent interval and no modelled communication enters
them.

## Questions

1. **Completion point (A).** In the installed Transformer Engine `p2p` path, is waiting immediately
   after the batched post safe for both ranks, and does it leave every computed value unchanged?
   In particular: is any send or receive buffer read or written by local work between its post and
   the library's own wait, or reused by a later round before that wait?
2. **Sufficiency (A, B).** Is "the receiver's completed buffer equals the peer's sent tensor" the
   whole story for every round of the forward and backward pass at two context-parallel ranks, or
   is there a received value that is not a single peer send (accumulated in place, split over
   several tensors, or packed with other content)?
3. **Fill point (C).** Under the fake backend, does the `p2p` path run unmodified on one GPU (peer
   selection from the group, the handles it waits on, any backend-specific call)? Is filling the
   receive buffer when the post returns equivalent to completion at the wait — that is, does the
   library never read the buffer's previous content after the post? State what "restoring the
   original destination buffer afterwards" in ticket 03's first criterion should mean here; my
   reading is "the original buffer object is filled in place and stays the object the library
   reads", and I intend to reword the criterion accordingly unless you see a real restore need.
4. **Identity derivation.** `exchange_parent` takes the timing capture's command object and reads
   two attributes of it. The operand run has no such command. Would you pass a small per-parent
   state carrying those attributes, or move the derivation to a place both can use? Which one keeps
   a single derivation without changing the published trace?
5. **Exactness.** Are the existing `compare_work` fields enough to claim that loss, gradients and
   optimizer state match for this case? From the frozen configuration and the library source, is
   there a source of non-determinism between the native four-GPU run and the one-GPU replay of one
   rank (attention backend selection, fused kernels, anything that depends on the world size or the
   device count) that the strict replay would expose or, worse, hide?
6. **Budget attribution (E).** Is attribution by observable post and wait events enough for the
   boundaries ticket 03 fixed (backward partial through the local query-gradient update before the
   wait, key/value-gradient correction after it; non-attention work before the first post, between
   invocations, after the last join)? Which existing mechanism in this repository should carry the
   attribution (the kernel ground-truth NVTX path, `analyze_nsys_launches.py`, CUDA events), and
   what would make the diagnostic replay's segments not transferable to the low-intrusion timing
   run?
7. **Cost of the native operand run.** The control case stored 447 GB for two ranks and fifteen
   steps, 408 GB of it reduction inputs (one stage's gradients, 13.7 GB per rank and step), and ran
   at about 480 s per step. The two-rank context-parallel case has four ranks and a real two-member
   gradient reduction, so I expect roughly 0.9 TB and about two hours on four H800. Is every stored
   reduction input needed for an exact replay of this case, and is there a safe way to store less
   or run faster without weakening the qualification?
