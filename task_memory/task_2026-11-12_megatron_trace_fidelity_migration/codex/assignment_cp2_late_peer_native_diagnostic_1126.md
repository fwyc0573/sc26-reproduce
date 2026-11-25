# Assignment: native diagnostic that shows what a late context-parallel peer holds up (`dense_te_cp2`)

## Goal

Ticket `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/tickets/03-cp2-operands-qualified-and-compared.md`,
Megatron-Core v0.20.0, case `dense_te_cp2` (four ranks, pipeline parallel 2, context parallel 2,
`p2p`, Transformer Engine 2.20.2, H800, `CUDA_DEVICE_MAX_CONNECTIONS=1`).

The simulator's attention graph needs to know what a rank's forward attention does while the
tensor of its context-parallel peer has not arrived yet. Review `bf6c98bb` decided that this cannot
be learned from the one-GPU replay and must be observed in a **separate native diagnostic run with
a deliberately late peer post**. Read the review in full before designing anything:
`/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/codex-review-bf6c98bb-caa2-46a2-921d-4576b792e88d/review.md`
(sections "What the pinned stack actually does", "Decisive experiment and interpretation",
findings F001 to F003, next actions 2 and 3). Its decision table is the acceptance rule of this
work; do not weaken or reinterpret it.

Build, and verify on CPU as far as possible, everything needed so that a GPU executor can run this
diagnostic once on four H800 and a reader can turn the result into one categorical verdict per rank
with full provenance. You do not run any GPU job.

## Approach (lead's decisions)

1. **The run.** The actual four-rank native forward and backward path of `dense_te_cp2` with real
   NCCL, under `nsys` with CUDA API and device activity and NVTX identity ranges, with the operand
   recorder **disabled** (it waits inside the post and would manufacture the effect). A short run
   with its own marker and purpose: registered warm-up, then a small predeclared number of
   diagnostic steps. It is never one of the matched native acceptance cells and never reuses their
   run.
2. **Three conditions, predeclared per invocation before the run starts** (a plan file, not a
   runtime choice): undisturbed, late peer, and sham. In the late-peer condition only the **peer's
   issuing thread** is delayed immediately before its matching batched post
   (`flash_attn_p2p_communicate` / `batch_isend_irecv`), by a configured delay (review suggests
   10 ms; make it a plan input, and have the reader verify that the delay exceeded the receiver's
   complete correction opportunity measured in the undisturbed condition). The receiver stays free
   to post and launch. The sham performs the same signalling and bookkeeping without delaying the
   matched exchange. Designated invocations rotate so that both context-parallel positions on both
   pipeline stages act as receiver, with repeated pairs. Disturbed invocations must be sparse
   enough that one disturbance has drained before the next (state and check the rule).
3. **Passive observation.** Do not add a receiver-side synchronization to obtain a timestamp. Use
   NVTX ranges and the profiler's own records. For each designated invocation the reader needs, on
   the receiver's own correlated timeline: post entry and return and the group-end launch; the
   local NCCL communication kernel(s) with start, end and stream; host wait entry and return with
   thread id and the event record/wait or any host synchronization API seen inside it; host launch,
   first device start and last device end of `partial.0`, `partial.1`, `correction.0`,
   `correction.1`, with stream and correlation ids; the join. Also the peer's post entry and
   return (for the record; decisive comparisons use the receiver's own clock). Record the
   effective wait settings of the worker (`TORCH_NCCL_BLOCKING_WAIT` and its legacy alias, any
   timeout), stream priorities, NCCL version, device, driver, connection setting.
4. **The reader.** A CPU tool that reads the four per-rank profiles plus the plan and writes a
   witness file and a verdict per rank, following the review's table exactly: `ready-stream`,
   `queue-held`, `held from the post`, `host issue held at the drain`, or no selection with the
   stated reason (no outstanding opportunity, stall elsewhere, partial hold, real concurrent
   compute, inconsistent trials, failed sham, timestamp uncertainty spanning the deciding
   inequality). The release landmark is the receiver's grouped Work completion established from
   its communication stream, not the sender's post and not the host wait return. A late sample
   must not be defined by requiring the observed `partial.0` to have finished. The verdict must be
   recomputable from the witness file alone.
5. **Provenance** (review F003). The witness file binds: run id, marker and purpose; raw profile
   digests; reader and rule version; case and source identities; NCCL build; device and driver;
   stream priorities; connection and blocking settings; the plan (step, condition, invocation,
   rank map); the sham result; the per-rank verdict. What may leave this run into the model is
   only the categorical ordering and its provenance: the reader must not output role prices, host
   gap prices, link latency or bandwidth, slowdown factors, parent residuals or step times.
6. **Reuse.** The elapsed-landmark instrument of commit `6dc97a3`
   (`tests/integration/megatron_fidelity/context_attention_landmarks.py`,
   `report_attention_landmarks.py`) already locates the library's forward boundaries from the
   pinned Transformer Engine source and patches the relevant entry points; the launch ownership
   rules in `context_budget_analysis.py` and `analyze_nsys_launches.py` already attribute device
   activity to roles. Reuse them instead of a second mechanism. The existing native run path
   (`capture_target_native.py`, `submit_target_native_timing.py`, the `nvtx` mode and its `nsys`
   use in earlier native captures) is the way to launch; add the new purpose through the existing
   registration where one exists.

## Scope

- Working root `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-budgets`, branch
  `trace-fidelity-cp2-budgets`, HEAD `d2829c1` (contains the simulator branch up to `8184b8d` and
  the landmark instrument). Nothing running binds this checkout.
- Prefer new files under `tests/integration/megatron_fidelity/` and a new unit test file. You may
  edit existing harness files of this checkout when the new purpose needs a registration or an
  optional hook; keep every existing mode byte-for-byte equivalent in behaviour when the new
  purpose is not selected, and list every edited existing file with the reason.
- Do not edit `megatron-sim-engine/`, `context_budget.py`, `simulate_trace_step.py` or the
  simulation unit tests: another assignment changes the graph and the budget reader in the
  simulator checkout at the same time.
- Do not edit the pinned Megatron target or installed libraries. No Git commits, no task-record
  edits, no GPU, no platform client, no cloud volume access.
- Naming: domain words only. Do not use `arm`, `helper`, `manager`, `data`, `process`, `bounded`,
  `enhanced`, `smart`, `robust`, `advanced` in identifiers or file names (say `condition`,
  `trial`, `late peer`, `sham`).
- No literals that depend on the case or hardware in code paths: delay, steps, designated
  invocations and expected counts come from the plan or the case registry; a missing value is an
  error with a clear message.
- Environment: `/data/ycfeng/tmp/codex-implement/9abf3080-c74e-41cc-bfc7-457813ba984f/env`
  (interpreter `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, paths of this checkout),
  `CUDA_VISIBLE_DEVICES=` empty for CPU checks, temporary files under `/data/ycfeng/tmp`.

## Acceptance

- A plan generator and a worker script such that a GPU executor needs only: a dry run, one
  four-H800 submission through the existing StepMind submitter pattern, and the reader. State the
  exact commands, the cloud output directory (under
  `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/`, fresh), expected wall
  time and expected profile sizes.
- CPU checks, with numbers: the hook delays only the designated peer post in the designated
  condition and does nothing in ordinary modes (prove with the existing probes that an ordinary
  native CPU run is unchanged); the reader on synthetic four-rank profiles returns each of the
  review's outcomes for the corresponding constructed timeline, including the three counterexamples
  of the review's reproduction (only `partial.0` crossing the release; host return after the
  release with late launches; failed sham), and refuses: a missing rank, a changed raw profile, a
  changed setting, a wrong peer or condition, a reused acceptance run identity.
- Existing focused tests of this checkout still pass (63 before your change):
  `test_nsys_launch_oracle.py`, `test_context_attention_simulation.py`,
  `test_context_attention_landmarks.py`; `git diff --check` clean.
- State plainly what could not be verified without a GPU (in particular whether NVTX and `nsys`
  expose the NCCL kernels and the Work completion with enough resolution, and how the reader
  decides when they do not).

## Return

Report in your output directory: design in one page (what is recorded, how the verdict follows),
files with file:line, commands and results (PASS / FAIL / NOT_RUN with numbers), the witness file
schema, the GPU handoff commands, risks, and questions for the lead.
