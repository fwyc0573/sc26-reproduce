# Review request: the first real diagnostic profile of `dense_te_cp2` — pricing basis, forward lane order, launch ownership

Report language: English. Design and evidence review. Do not edit any file except your report.
Review the fixed state `701b0ee` of branch `trace-fidelity-cp2-simulator`; an implementation task
and the lead edit the working tree in parallel, so read sources through Git objects
(`git show 701b0ee:<path>`), not the working files.

Working root: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-simulator`.
`T` = `task_memory/task_2026-11-12_megatron_trace_fidelity_migration`,
`H` = `tests/integration/megatron_fidelity`, `S` = `/data/ycfeng/tmp/cp2-budgets-accept-1125`,
`L` = `/data/ycfeng/tmp/cp2-pilot-20261125`.

## Background

Megatron-Core v0.20.0, case `dense_te_cp2`: dense GPT, BF16, Transformer Engine 2.20.2 attention,
32 layers, hidden 4096, sequence 256, 4 microbatches, pipeline parallel 2, context parallel 2
(`p2p`), four ranks, H800. Ticket `T/tickets/03-cp2-operands-qualified-and-compared.md`: the
simulator (`megatron-sim-engine/src/core/context_attention.py::p2p_attention`) schedules every
attention invocation as a graph whose compute nodes need measured prices; the prices come from a
one-GPU diagnostic replay of each logical rank under `nsys` (`H/context_budget*.py`), are pooled,
frozen, and then the simulated step is compared with native timed cells (5% / 10% limits).

Your review `41d461b8` (`T/codex-review-41d461b8-0300-4cc6-83e0-3abcf2b34acd/review.md`) of this
path was closed on CPU fixtures (commit `c912037`, report
`T/test_report_2026-11-25_dense_te_cp2_attention_budget_cpu.md`). Its last section asked for the
measurement that now exists: a two-step native pilot was recorded on four H800, qualified, replayed
strictly on one H800 for ranks 0 and 3 (exact), and replayed once more per rank in diagnostic mode
under `nsys` (job `exp-1126-005937-947964`, `CUDA_DEVICE_MAX_CONNECTIONS=1`, step 0 warm-up, step 1
measured).

## Evidence (local copies; read-only)

- Profiles: `L/diag/rank{0,3}/diagnostic.sqlite` and `L/diag/rank{0,3}/samples/business.json`.
- The report-only analysis at `701b0ee` refuses both profiles (see question 3). With the two
  refusals turned into counted observations by `S/real_survey.py` (a survey wrapper, not a proposed
  change; it also needs the one-line candidate `S/owner_rule_candidate.patch`), the analysis
  completes; its output is `S/survey-rank0.json` and `S/survey-rank3.json` (same structure as the
  report-only output: `samples[0].parents[*].{roles,waits,forward_overlap,role_totals}`).
  Command: `CUDA_VISIBLE_DEVICES= /data/ycfeng/envs/megatron-core020-cu130/bin/python -B S/real_survey.py <working root>/tests/integration/megatron_fidelity L/diag/rank0/samples/business.json L/diag/rank0/diagnostic.sqlite <fresh output>`
  (it must run from this checkout: the evidence binds absolute source paths).
- Native timed commands of the same case (four-H800 structural capture of ticket 02, last step):
  `/data/ycfeng/tmp/cp2-gpu-20261125/samples/rank{0..3}.txt`; native iteration times in
  `/data/ycfeng/tmp/cp2-gpu-20261125/worker_logs/` (651 to 699 ms per iteration after warm-up).

Measured, step 1 of the pilot, ranks 0 (stage 0, CP position 0) and 3 (stage 1, CP position 1):

| Quantity | Rank 0 | Rank 3 |
| --- | --- | --- |
| Forward invocations with both lanes present | 64 of 64 | 64 of 64 |
| Invocations in which lane-1 work was issued while earlier lane-0 work was still outstanding | 0 | 0 |
| Kernel overlap between the lanes | 0 in all 64 | 0 in all 64 |
| Issue order inside every forward invocation | `setup, partial.0, partial.1, correction.0, correction.1` | same |
| GPU-active time of one forward attention invocation (all roles) | about 0.032 ms | about 0.032 ms |
| Host wall time of one forward attention invocation (hook range, under `nsys`), median | 1.77 ms | 1.77 ms |
| GPU-active time of one forward parent (16 layers) | 3.68 ms | about 3.7 ms |
| Host wall time of that forward command under `nsys`, replay input excluded | 77 ms | similar |
| GPU-active time of one backward parent | 18.5 ms | similar |
| Host wall time of that backward command under `nsys`, replay input excluded | 84 ms | similar |
| Native timed `forward_step` (four-rank run, CUDA-event elapsed) | 51.0 to 53.8 ms | 51.9 to 57.7 ms |
| Native timed `backward_step` | 41.7 to 48.0 ms | 41.3 to 47.4 ms |
| GPU-active compute of the whole measured step inside forward and backward parents | 88.5 ms | 89.3 ms |

Reading of the lead (verify it): this case is bound by the host, not by the GPU. Each attention
piece is about ten microseconds of GPU work; the GPU has finished it before the host issues the
next one. The frozen budget, as implemented, prices every graph node with `active_ms`, the union of
GPU activity (`H/context_budget.py::pool`, `project`; `H/context_budget_analysis.py::active_clock`:
"dispatch gaps never advance this clock"; `p2p_attention` strategy description: "Posts do not model
host issue order or charge launch intervals"). A forward parent priced this way is about 3.7 ms
plus exposed waits, while the native timed command, which the formal comparison uses, is about
51 to 57 ms. The earlier dense cases without context parallel do not have this problem because
their command price is the timed replay duration of the whole command (CUDA-event elapsed,
replay input excluded), which contains the host dispatch time.

Also relevant: the generic two-stream probe on one H800 (`T/…attention_budget_cpu.md`, last
section): with `CUDA_DEVICE_MAX_CONNECTIONS=1` large kernels on two streams execute in launch order
and the makespan equals the sum.

## Questions

1. **Pricing basis.** Is the lead's reading correct that GPU-active prices cannot reproduce the
   timed native parents of this case, by roughly an order of magnitude in forward? Check it against
   the code path that turns a frozen budget into simulated parent durations and against the native
   cells the formal comparison reads. If correct: which quantity should the graph nodes consume so
   that (a) a host-bound case and a GPU-bound case are both priced correctly, (b) the price is
   measured in replay and frozen independently of the native acceptance cells, (c) the intrusion of
   `nsys` and of the diagnostic hooks (77 ms against a native 51 ms for the same command) does not
   enter the price, (d) no tuned factor is introduced, and (e) the decisions already adopted stay
   true or are explicitly revised (ticket 03: budgets are not obtained by reducing the native
   parent by modelled communication; non-attention work is placed where it occurs; roles are
   attributed by GPU launch, not by the host interval between a post and a wait). Candidates the
   lead sees; assess them and propose better ones:
   - elapsed time between observed landmarks on the device timeline of the low-intrusion timed
     replay (CUDA-event elapsed between role boundaries, replay input and exposed external waits
     excluded), with the `nsys` diagnostic used only to establish which launches belong to which
     role and in which order;
   - GPU-active prices as now, plus host issue intervals as separate priced nodes per role;
   - the timed replay duration of the parent, divided among roles by a measured share.
   State what each needs to be measured, on which run, what the held-out check would compare, and
   what must change in `H/context_budget*.py`, in the capture hooks and in `p2p_attention`. Say
   which parts of the CPU-accepted budget path survive unchanged.
2. **Forward lane order.** Given 128 of 128 forward invocations without any opportunity to overlap
   and the fixed issue order above, should the graph compose one rank's forward compute nodes
   serially in issue order (`partial.0 → partial.1 → correction.0 → correction.1`) instead of the
   present two parallel lanes? Is that a property of the strategy, of the graph, or a per-run
   device or regime property recorded with the trace (`CUDA_DEVICE_MAX_CONNECTIONS`, host-bound or
   not)? What would be wrong with serial composition in a GPU-bound case with the same setting, in
   view of the generic probe? Which evidence from the fifteen-step run would you require before
   the rule is accepted, and what does the rule change for the backward pass, where the library
   waits on the same exchange twice?
3. **Launch ownership on real profiles.** Two refusals introduced for F002 fire on legitimate
   real launches:
   - `H/analyze_nsys_launches.py::analyze` ("Conflicting launch owners"): the capture labels every
     native `torch.distributed.all_reduce` and `broadcast` with a command object that is never
     entered, so only a `phase=comm` range with its own `cmd_uid` exists
     (`megatron/profiler/core020_capture.py::observed`, lines 249 to 253 and 774 to 776). Inside
     `dp_allreduce` (state `finalize`) this is nested in that command's own ranges. Candidate
     `S/owner_rule_candidate.patch`: a `comm` phase never conflicts (the communication belongs to
     the command that issues it); a `compute` phase naming another command still conflicts, so the
     control of F002 keeps refusing.
   - `H/context_budget_analysis.py::attribute_step` ("missing launch provenance"): 16 (rank 0) and
     19 (rank 3) launches of one to four microseconds each are issued on the step thread while no
     command is open (`aten::zeros`, `aten::add_`, `aten::item`, `aten::to`, and on the last stage
     `aten::vstack`, `aten::sum`, `aten::div`): bookkeeping of the native training loop between
     commands. Candidate: a launch on the thread that owns the step range, enclosed by the step
     range and by no command range, is excluded as work outside every command and reported with
     count and GPU time; a launch on any other thread without provenance is still refused. This
     collides with the F002 control that shortens a parent and expects its first and last launch
     to be refused, because that launch then is, by the ranges alone, indistinguishable from the
     real bookkeeping. Which evidence separates the two (for example the profiler operator ranges
     that enclose the launch, the capture's guarantee that a command range is pushed around the
     native call, a conservation check against the command's own record), or is the control
     modelling a state the capture cannot produce?
   Give the rule for both cases and the controls that keep F002 closed.
4. **Order of work.** The fifteen-step native recording (four H800, about 1 TB, about one hour with
   the faster hashing of `0434e9d`), its qualification and the four strict replays are needed for
   any basis. Is there any reason to change what the recording stores, or what the strict or
   diagnostic replays run, before spending that GPU time? If the answer to question 1 moves the
   price measurement into the timed replay, say what the timed replay must record that it does not
   record today, so that it is added before the fifteen-step replays.

## Expected return

Per question: verdict, the evidence you checked (path and line), the rule or design you
recommend, alternatives rejected and why, and the controls and measurements that would falsify it.
Mark inference as inference. A short list at the end: what the lead should assign next, in order.
