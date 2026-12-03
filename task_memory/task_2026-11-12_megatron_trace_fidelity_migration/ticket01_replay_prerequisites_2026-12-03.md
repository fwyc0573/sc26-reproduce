# Ticket 01 replay prerequisites — bounded local inspection

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Inspected the short CP1 registration, selected local receipts/source identities and existing replay launcher; identified deleted-input history and stale readiness without running preparation or certification. |

## Result and scope

**Ticket 01 is not currently a replay-only GPU continuation.** Local historical records say its native operand store was deleted on November 27. The retained qualification also lacks the dataloader flag operand now required by the actual replay entry. Its November 26 readiness has demonstrably changed source pins. Re-running the eight registered replay units against those receipts would not repair these prerequisites.

Inspected checkout: `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation` (`C`), observed HEAD `69bb336`. `T=C/task_memory/task_2026-11-12_megatron_trace_fidelity_migration`; `H=C/tests/integration/megatron_fidelity`. All abbreviated paths below resolve against these definitions. This is evidence inspection, **not a fresh readiness certification**.

The latest requirements and current plan require completion of effective criteria. Ticket 01 remains the short, sequence-256 Transformer Engine regression: criteria 1–2 recorded complete, 3–5 pending. Ticket 03 criteria 1–3 remain complete, containment goes to long Ticket 07, and short-shape criteria 5–8 remain superseded. Neither long-case work nor optional I001 was investigated.

## 1. Observed local inputs and their limits

| Input | Exact local evidence | Observation / reuse limit |
| --- | --- | --- |
| Frozen workload | `H/frozen_cases/dense_te_cp1.json`; registration `H/target_timing_cases.py:285–293` | World2, TP1/PP2/CP1/EP1, BF16 TE, sequence256, 32 layers, hidden4096, four microbatches, 15 steps. No sequence parallelism, distributed optimizer or gradient overlap. Configuration SHA256 `a5fb48f55ebb9b8b9f99d397ca5248fdd4df6313ab9770052f9477427e21235e` matches both readiness and native business. |
| Native capture publication | `T/target_dense_te_cp1_native_inputs_business_20261125cp1inputs.json`, corresponding `_submission_20261125cp1inputs.json` and `_20261125cp1inputs_verified.json` | Business SHA256 `b410d945af4aa82f65fbc881e385ec2dddfcf6cf92c077a019064c9122519c1b` matches the local verifier. Receipts report 30 rank-steps, `Succeeded`, owner0, source release for `exp-1125-163445-719031`. These are retained publication facts, not proof the tensors still exist. |
| Operand qualification | `T/target_dense_te_cp1_operands_20261125cp1operands.json`; `T/target_dense_te_cp1_operand_qualification_submission_20261125cp1operands.json` | Qualification SHA256 `cec90f2b9ba961759f1e2112db2e4eca96dc01a9dd7f407a86c8912229c29439`; native-business pin matches the preceding row. Reports 2 ranks ×15 steps, 120 pipeline operands, 301 input-only reductions, passed/released. **No `dataloader_flags_sent` field.** Only the historical qualifier source is pinned in its own source map. |
| Latest registered replay readiness | `T/target_dense_te_cp1_timing_cpu_20261126cp1formal4.json`; `T/target_dense_te_cp1_operand_cpu_20261126cp1formal4.json` | Aggregate SHA256 `c2d8f3155d3d2dbf270aab9eaf7168c415eb9a8618d7db8629ee050e987d592d`; child SHA256 `4368075c024cfa79e88fde13bd94ec7f45f51ac1de0632262379d97762e8ba36` matches the aggregate's child pin. Aggregate records 1,702 source entries. Its historical passed flags are not current admission. |
| Native timing reference | `T/target_dense_te_cp1_native_timing_{plan,submission,business,verified}_20261125cp1formal.json` | Business SHA256 `6b400e6ed6d8d9ecdb4a522897223733a3f73177e83b65985514aae07f2dd899` matches local verifier. Receipts report six successful windows: off/NVTX ×3 repetitions, each 5 warmup +10 measured steps on two ranks; `exp-1125-200409-105833`, owner0, released. Retained local business includes all distributed-step sample arrays and profile paths. Registry deliberately retains `released_timing_marker="20261125cp1formal"`. |
| Old replay results | `T/target_dense_te_cp1_timing_business_20261125cp1formal_rank0.json`; matching submission | Local business is incomplete/failed: only first off command passes; owner receipt says Stopped, freeze not released. It cannot supply a formal matrix. |

### Selected cheap source checks

Compared only named small files with their recorded digests; no source-tree hash sweep:

| Relative to H unless noted | Readiness pin → current SHA256 prefix | Result |
| --- | --- | --- |
| `target_timing_cases.py` | `c969c8974b41` → `5644a680e8be` | Changed |
| `target_dense_timing_matrix.py` | `8062c4c9a69c` → `2ca973076af7` | Changed |
| `probe_target_model_constructors.py` | `9548dbe62423` → `0153abfcb76b` | Changed |
| `target_work_audit.py` | `a3d2f9590489` → `ba3e3511a50e` | Changed |
| `capture_target_native.py` | `9121c9101d8f` → `0db63bb2b646` | Changed |
| `target_dataloader_flags.py` | No readiness pin | Present in current source |
| `/data/ycfeng/tmp/megatron-target-685fb8b/pretrain_gpt.py` | `ead299ef4e42` → same | Selected target identity unchanged |
| `/data/ycfeng/tmp/megatron-target-685fb8b/megatron/core/extensions/transformer_engine.py` | `6ee4807baa38` → same | Selected target identity unchanged |

`replay_retry_prerequisites()` (`H/target_dense_timing_matrix.py:606–630`) explicitly compares the current constructor probe with this receipt before `validate_control_readiness()` checks the complete manifest. The changed constructor pin alone establishes that old readiness cannot admit today's sources. This is a correct provenance refusal, not a demonstrated code defect. The two unchanged target files do **not** certify the full target checkout/runtime.

### Historical deletion and the now-required missing operand

`T/progress.md:9789–9835`, the November 27 cleanup entry, reports deletion and trash purge of:

```text
/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp1_native_inputs_20261125cp1inputs
```

Reported size: **447 GiB**. It explicitly identifies this as Ticket 01's parked replay input and states that old recordings predate the dataloader flag record. No cloud path was accessed in this inspection; present deletion/restoration status is therefore **unknown**, with deletion the latest inspected local record.

The native business points to `samples/audit/rank{0,1}.json`, `samples/audit/initial/rank{0,1}.pt` and the corresponding pipeline/reduction operands under that store. Initial states alone are recorded as 20,641,281,221 and 20,590,999,407 bytes. The local JSON receipts are not substitutes for those tensors.

The actual current entry `H/target_dense_fake_work.py:375–376` calls `replay_dataloader_flags()`. `H/target_dataloader_flags.py:23–25,62–66` requires both the native audit's flag record and qualification's `dataloader_flags_sent`, with explicit refusal to use a recording that predates them. The missing qualification field is observed locally; absence in each remote audit is past reported evidence, not newly inspected. Restoring the old tensor directory alone would not make its unchanged qualification admissible. Do not synthesize the flags or relax this guard.

## 2. CPU work available without a GPU decision

The existing mechanism is `H/prepare_target_dense_overlap_timing_cpu.py`, despite its overlap-oriented filename. It already accepts `--case dense_te_cp1`, runs all-rank argument preparation, TE constructors, capture seams and dense replay fixtures, and publishes source-bound readiness. **No new helper, registry mechanism or simulator repair is established as necessary by this inspection.**

The useful CPU prerequisite is a fresh readiness publication after the lead registers fresh native/operand/readiness identities. Do not overwrite the historical receipts. Register identities **before** recording: readiness pins `target_timing_cases.py`; changing it afterward recreates the November 26 stale-manifest failure. Because the old operand store cannot currently support replay, merely creating another timing plan against `20261125cp1inputs` is not the next action.

Exact existing CPU command shape for the lead's subsequent execution, **not executed here**; the two destination names must first be selected as the fresh canonical registration rather than silently replacing `formal4`:

```bash
cd /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation
H="$PWD/tests/integration/megatron_fidelity"
T="$PWD/task_memory/task_2026-11-12_megatron_trace_fidelity_migration"
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= \
  /data/ycfeng/envs/megatron-core020-cu130/bin/python -B \
  "$H/prepare_target_dense_overlap_timing_cpu.py" \
  --case dense_te_cp1 \
  --target-source /data/ycfeng/tmp/megatron-target-685fb8b \
  --temporary-directory /data/ycfeng/tmp/ticket01_prerequisites_20261203/readiness \
  --native-cpu-output "$T/target_dense_te_cp1_operand_cpu_20261203cp1readiness.json" \
  --output "$T/target_dense_te_cp1_timing_cpu_20261203cp1readiness.json"
```

This future command intentionally performs real CPU prerequisites and full source binding; the present assignment prohibited executing it. Its success would establish CPU readiness only, not recover the deleted native data, qualify new real operands, authorize GPU spending or establish timing accuracy.

## 3. Exact registered replay units and cost boundary

Source: `H/target_timing_cases.py:460–486,536–545`; `H/target_dense_timing_matrix.py:741–798`. Static reading only; `unit_contract()` was **not executed**.

| Units | Count | Registered bound per unit | Total registered allowance |
| --- | ---: | ---: | ---: |
| `rank0/strict`, `rank1/strict` | 2 | 55 minutes | 110 GPU-minutes |
| `rank{0,1}/rep{0,1,2}` | 6 | 104 minutes | 624 GPU-minutes |
| **Replay first attempts** | **8 allocations** | **One H800 each** | **734 GPU-minutes =12 h14 min** |

Each repetition unit runs all four modes `off,on,nvtx,on_nvtx`; each mode has 15 steps. Total: 24 timed commands/360 rank-steps plus two strict commands/30 rank-steps. Every repetition depends on its own rank's released strict unit. No historical partial result reduces these counts: the adopted November 26 decision explicitly reruns both ranks and forbids splicing the old successful rank1 into a new matrix (`progress.md:8344–8368`).

Resources: one replica, **1 H800 /8 CPU /128000 MiB** per unit; OMP/MKL8; total task ceiling8 H800. Active `allocation-v1` uses 120 minutes minus15 margin =105-minute admission cap; the bounds include allocation startup through worker publication, exclude queue delay and post-terminal host release. The strict55 comes from45.47+9.53 minutes; repetition104 from96+8 minutes. These are **registered operational allowances**, not new measurements or invented averages. The 104-minute unit has only one minute of headroom below the cap.

One replacement per unit is registered only for documented external causes (`controller_stop`, `Preempted`, `Evicted`); a full duplicate allowance would be1,468 GPU-minutes, not the baseline requirement or automatic authorization. Current launcher `H/submit_target_dense_timing_matrix.py:286–289` actually sets `preemptible=False`; the 120-minute reference is a bound policy, not a claim that this launcher submits preemptible jobs.

**734 GPU-minutes is not the total remaining Ticket 01 budget.** A fresh native operand recording is additionally indicated by the deleted store/missing flags. Its registered workload is two ranks ×15 steps, and the old native launcher requested2 H800,16 CPU,128 GB (the exact current recapture resource choice remains the lead's). The old owner reports container execution09:04:44–11:07:58Z, **123 min14 s**, already longer than105 minutes; that is a historical observation, not a safe bound for a new capture. No fresh capture duration/storage budget was established here. Do not apply strict55 or replay104 to native capture or present an invented all-in total.

Once actual prerequisites are replaced and admitted, the existing path remains:

```text
H/target_dense_timing_matrix.py --case dense_te_cp1 --marker <fresh-replay-marker> --output <canonical-plan>
H/submit_target_dense_timing_matrix.py --matrix <canonical-plan> --matrix-sha256 <digest> --rank 0 --unit strict --attempt 0
```

The latter is a **lead-only future GPU operation**, not an instruction to submit now. Repeat only the units in the registered eight-unit matrix after their dependencies pass.

## 4. Can retained results avoid another allocation?

- **Native step reporting: yes, immediately from local retained results.** The verified native business contains the untrimmed distributed-step arrays for all six windows. Historical off medians are355.40/354.66/374.74 ms; profiled NVTX medians532.98/493.63/535.30 ms. Do not replace the off reference with those perturbed NVTX values. These values were reported previously; no production analysis was run here.
- **Native compute attribution: potentially yes, on CPU, without another native timing allocation.** The same business identifies `.../target_dense_te_cp1_native_timing_20261125cp1formal/repetition{0,1,2}_nvtx.nsys-rep`. `H/submit_target_dense_q6_analysis.py --kind native --case dense_te_cp1 --native-marker 20261125cp1formal --matrix <retained-case-plan> --marker <fresh-analysis-marker>` is the existing zero-GPU route (4 CPU/64 GB). It reads retained profiles through a worker and needs their present existence/identity checked first. Those profiles and any already-derived launch summaries were not accessed here. GPU activity minus active-interval union cannot be recovered from local step-time summaries alone.
- **Full simulator/matched report: no, not from the inspected retained results.** The canonical task directory has only the incomplete original rank0 replay business, no released short-case eight-unit matrix or CP1 Q6 analysis. The small local `/data/ycfeng/tmp/cp1-gpu-20261126/turn2_terminal_summary_20261126cp1formal2.json` reports strict success on both ranks, rank0 Stopped8/12 and rank1 Succeeded12/12; it is historical evidence, not a current release. Current `MatrixRelease.resolve()` requires all rank/unit releases for formal analysis (or both ranks' rep0 units for admission). `analyze_target_dense_q6.py:353–356` requires every case rank for simulation assembly. The earlier explicit no-splicing decision prevents using the stopped rank to fill the gap.
- **No separate simulator GPU allocation is needed after valid replay artifacts exist.** `submit_target_dense_q6_analysis.py` already performs attribution and unchanged-simulator comparison in a zero-GPU owner. Ticket01's pipeline-byte criterion remains actual send/receive/trace agreement, not just arithmetic: current frozen shape implies `[256,1,4096]` BF16,2,097,152 bytes per payload, but no new native-versus-simulator comparison was performed.

## 5. Inspection limits and route self-check

Used bounded `sed`/`rg` reads, immediate-directory filename listings, `git rev-parse --short HEAD`, and inline Python3 stdlib JSON/hash inspection of selected files. Interpreter: Python3.10.6; no conda activation. Initial `python` command was unavailable (`command not found`,127); the same metadata inspection used `python3 -B`. No tests, Torch/CUDA, preparation/submit tools, production analyzers, platform/auth/SSH/cloud access, installs or Git mutations ran. No formal PASS is claimed. The report is the sole intentional persistent write.

Checkpoint against the delegated mainline: local identity/input inventory complete; registered unit/resource inventory complete; reuse decision complete. D1–D3 and D5–D7 show no continuing detour; D4 is outside this single bounded slice's ownership. S5 is material: Ticket01's November26 "ready" text is superseded by November27 deletion and current source identities. The lead should update that status, not rerun a readiness sweep to rediscover it. Other tickets, superseded short numerical work and optional I001 remain untouched.

## Single next decision for the lead

**Prepare a fresh two-rank short-case native operand recording, rather than attempting the stale replay matrix.** First select fresh evidence identities and complete the existing CPU readiness command above; then put the native capture's explicit runtime/storage bound to the user before any allocation. The registered replay allowance remains8 one-H800 units/734 GPU-minutes, while native recapture has no established current upper bound and historically wrote447 GiB.

Focused grilling question for the lead to surface if recapture spending is not already covered: **“May we prepare fresh two-GPU short-control operands, with a separately bounded capture budget, to finish Ticket01? The old447-GiB input store was deleted and its qualification lacks a required recorded input; using the old receipts cannot complete replay. Recommended: prepare this route while long-case work continues; otherwise hold this dependent ticket for your explicit redirection.”** This requests a route decision, not approval of an unbounded capture. No new GPU decision or operation was taken here.
