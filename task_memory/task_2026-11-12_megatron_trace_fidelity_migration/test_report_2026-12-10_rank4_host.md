# Ticket 10: can two measured host paths explain the eight-rank error?

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Record the complete original native activity read and the independent E2E milestone decision. |
| 2026-12-10 | Verify terminal originals and compare all ten steps for the joint and two single-rank tests. |
| 2026-12-10 | Separate historical probe preparation from actual submission; retain prior evidence and the new same-device test. |
| 2026-12-10 | Set the same-invocation test and establish the bound from work that never visits rank 4. |

**Verified result.** The same-device rank 2/4 experiment completed. The full eight-rank rep0 median was **692.005 ms** vs **667.745 ms** native (+24.260 ms, +3.63%), down from **850.350 ms** (+27.35%) with older measurements. Nine of ten steps were within 10%; ordinal 11 stayed at 873.500 vs 674.422 ms (+29.52%), with the unchanged 1↔5 PP pair already imposing an 862.400 ms minimum. The engine and six other ranks did not change. This demonstrates measurement sensitivity, not a processor-specific cause or a formal gate pass. Both sets of measurements are retained; the formal matrix remains 0/24.

| Which rank captures were refreshed | Eight-rank median ms | Absolute error ms | Relative error | Steps within 10% |
| --- | ---: | ---: | ---: | ---: |
| None (original) | 850.350 | 182.605 | 27.35% | 0/10 |
| 2 only | 850.350 | 182.605 | 27.35% | 0/10 |
| 4 only | 795.595 | 127.850 | 19.15% | 0/10 |
| 2 and 4 (declared primary) | 692.005 | 24.260 | 3.63% | 9/10 |

Each full-window comparison used the same reference. The two single-rank sensitivity tests use the same fresh data, with only that rank refreshed. A single rank's median improvement cannot be added to another's. The 158.345 ms change in the primary prediction accounts for 86.71% of the old median error *in this counterfactual with these input files*. It does not estimate a population fraction or a causal effect of one CPU. Unchanged six inputs + two stage schedules per step match 80/80 historical digests; logical workloads, routing, optimizer and inputs match for both refreshed ranks. Platform node, GPU, wall-clock time and concurrent conditions differ; child order also differs from the original quartets. The floor using compute and PP order alone falls from 839.7845 to 680.815 ms. Repricing communication is not warranted.

| Ordinal | Native ms | Old prediction ms | New prediction ms | Absolute error ms | Relative error |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 663.144 | 936.710 | 694.900 | 31.756 | 4.79% |
| 6 | 670.680 | 843.820 | 696.760 | 26.080 | 3.89% |
| 7 | 674.648 | 923.340 | 687.720 | 13.072 | 1.94% |
| 8 | 680.502 | 889.840 | 691.130 | 10.628 | 1.56% |
| 9 | 679.851 | 810.630 | 692.880 | 13.029 | 1.92% |
| 10 | 664.810 | 823.420 | 689.310 | 24.500 | 3.69% |
| 11 | 674.422 | 873.500 | 873.500 | 199.078 | 29.52% |
| 12 | 663.183 | 856.880 | 689.110 | 25.927 | 3.91% |
| 13 | 662.972 | 749.280 | 722.900 | 59.928 | 9.04% |
| 14 | 664.708 | 799.380 | 689.910 | 25.202 | 3.79% |

| Logical rank | Native rank wall ms | Old off → new off ms | Old on → new on ms | Old on CMD total → new ms |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 667.159 | 712.734 → 643.402 | 817.709 → 727.195 | 697.045 → 601.150 |
| 4 | 667.745 | 784.385 → 665.707 | 903.808 → 748.263 | 776.135 → 630.230 |

The old off runs exceeded the native distributed max 10/10 times each; the new off runs do so 1/10 (rank 2) and 4/10 (rank 4). Wall and CUDA-event CMD totals have different boundaries; neither is distributed E2E. Unprofiled off/on supplies no replacement evidence for the 5% compute criterion. Previously measured explicit active misses remain: rank 2 backward +9.80% and total +5.13%, rank 6 backward +7.04%.

**Actual execution and publication.** Personal creator `i-fengyicheng`, node `gpu-h800-0406.host.platform.shaipower.com`, GPU `GPU-b08ccf35-7525-8799-183b-653f0cb7300c`, replica `00a64d0b-9752-4376-a3d1-f9678babd3fd`, RJob and replica Succeeded, container exit 0, restart count 0. All four commands passed 15 steps including 10 measured; off/on raw counts were 0/490 on rank 2 and 0/540 on rank 4. Every command ran on the same H800 and used the pinned image and Python 3.12.13. The monitor observed 425.739 s (7.096 GPU-min) from first Running to first Succeeded, below the 40-minute cap. The initial external read after Succeeded saw 15 files/50,902,555 bytes and rejected a nonstable file read (size or mtime); launcher exited 1. The later read saw 17 files/57,091,255 bytes. Running the unchanged terminal predicates against the *same terminal job*, including all file sizes, SHA and owner/placement checks, passed. No original was changed and no new GPU job was submitted. The diagnostic has an explicit post-terminal verification; the initial owner exit is not rewritten.

**Reproduction.** `bash /data/ycfeng/tmp/t10-r4-probe-dec10/run_window.sh` executes the paired comparison, the zero-transport floor and the per-rank clock summaries. Single-rank sensitivities were run on CPU with the same interpreter: `systemd-run --user --scope --quiet -p MemoryMax=30G "$PY" -B "$D/same_node_e2e.py" 2` (then `4`). `PY=/data/ycfeng/envs/megatron-core020-cu130/bin/python`, simulator revision `c6b472f`, `H800_SXM`, measured collective tables, 8 ranks, PP2/TP1/EP2/CP1, eight microbatches, no slowdown. Historical original command `systemd-run --user --scope --quiet -p MemoryMax=30G timeout 60s python3 -B /data/ycfeng/tmp/t10-r4-untimed-ranks/compare.py`. The three `e2e-result.json` files retain each executable and full argv. Terminal reread: with the personal environment from `admission/launch.sh`, `PYTHONPATH=/data/ycfeng/steptron "$STEPMIND_PYTHON" -B "$D/verify_terminal.py"` (one-time release). [Selected evidence bundle](phase_m_expert_overlap_20261210_same_device_e2e.tar.gz).

**Independent milestone review and decision.** AGY (Gemini 4 Carbon Medium, read-only, 1,800 s timeout, exit 0) inspected the full comparison and its input receipts. We verified the four median comparisons above, retained both cohorts and ordinal 11, and kept the result diagnostic. The review suggested a separately scheduled eight-GPU allocation: collect fresh native `off` then the eight logical ranks’ `off/on` on the corresponding physical GPUs and CPU sets; use all steps and decide the run order before collecting data. Eight original rank plans bind the same 1,881 source digests, training configuration, native input directory and qualification. Historic native medians 667.745, 757.920 and 691.408 ms are references only. A fresh native capture is required in that allocation. A one-GPU worker checks its own placement; do not claim that an eight-GPU pod satisfies that contract or substitute an environment override. This paired run has not been submitted. A changed difference would not identify CPU/wrapper causation by itself; likewise the 11.190 ms difference between the new floor and the simulator median is not a measured communication time. The review read an earlier report snapshot; its two information gaps are closed by the step table and the CPU read below. See `reviews/milestone-review.md` and `analysis/held-out-readiness.json` in the evidence bundle.

**Native compute evidence, all three repetitions.** On CPU, the production activity reader and summarizer read the final 80 original rank-steps from the 4,039,507,968-byte rep2 SQLite. All 4,520 outside-CMD device activities (3,480 kernels, 1,040 copies) were independently checked against their original table rowids. There were no missing or ambiguous runtime matches among the eight training PIDs. For each step, ranks 0–3 recorded 62 kernels and 17 copies (union 0.093411–0.098402 ms); ranks 4–7 recorded 25 and 9 (0.044898–0.047329 ms). Counts by activity type matched the corresponding steps from repetitions 0 and 1 in 160/160 comparisons. This closes the missing native read: 240/240 observed, 0/240 qualified without an accepted policy. For example, on rep2 rank 1 ordinal 5, 16 launches under `aten::mul` have two different full kernel names, eight of each. Count or short name alone does not establish their source. No outside-CMD time was added to compute. `residual/test_report_2026-12-10_rep2_native_residual.md` in the bundle has commands, environment, original profile identity and verification limits; `residual/rep2.json.gz` decompresses to the original per-launch records, SHA-256 `d8828fa5d9c6b33da0e839f07de1d36232dddaa04f22bf8029a109feaf2f7859`.

**Formal elapsed remains unproved.** The production timing watchdog starts at first observed Running and tests for a terminal state before enforcing the spending timeout. On the original rank 4, PodScheduled/worker start/watchdog start were 07:00:26Z/07:03:45Z/07:03:51Z. The exact personal API object had no deadline/timeout-named key anywhere in its serialized spec (`analysis/deadline.json`); this does not rule out an undisclosed platform rule. A timeout on one identity read does not bound the child, profile flush or final publication. The 8 strict + 8 rep0 successful receipts are observations, not approved future elapsed bounds. Do not submit a formal 32-key plan with invented margins.

**Current experiment — T10-R24.** The original six-command study described below was retired. Its attempt `exp-1210-163115-942522` (UID `4a11641c-b1f7-41aa-bdd1-6da219dd6c98`) was stopped by the owner's monitor while Pending. The personal API showed Stopped, no replica, no cloud directory and zero bytes; it yielded no GPU or E2E evidence. The monitor compared `128000Mi` with `125Gi` as different strings; the resource values are equal. Against that original live object, the corrected byte comparison accepts 125 GiB and rejects both 124 and 126 GiB. Its preflight-only six-command successor was never submitted. Runtime investigation was local.

The previous native-off, replay-off and replay-on business reports (24 originals) matched their released identities, SHA and byte counts. The 80 rank/ordinal positions matched training configuration, forwards, backwards, optimizer and gradient norm. Untimed replay on ranks 2/4 exceeded the native distributed maximum on **10/10 steps for each**; only 1/60 positions on the other six ranks exceeded their own rank's native time. Both outliers ran on `gpu-h800-0040`, `GPU-784f7087-a365-9494-7565-c672be1b7287`. Their native/replay-off medians were 667.159/712.734 and 667.745/784.385 ms. The two intact other PP pairs leave a 669.140 ms compute-only floor; this does not predict what a recollection will produce.

**Independent design review.** AGY (Gemini 4 Carbon Medium, read-only, timeout 1800 s, exit 0) recommended measuring the same two ranks on a different machine and moving directly to the full-step comparison. Adopted. A previous review inference about 44 gaps covering all wrapper code lacks a source-level containment proof; neither that exclusion, an assumed CPU type, nor timings copied from another rank are used.

**Submitted configuration.** New RJob `exp-1210-173349-094142`, UID `4d41b3a3-5c98-4f99-a3ae-8226083d4d39`. Four serial invocations: rank 2 off, rank 4 off, rank 4 on, rank 2 on. Identical per-rank child argv except output. No Nsight or probe; five warmup plus ten measured per invocation. One H800, eight CPUs, 128000 MiB, 40 running minutes and 512 MiB for a distinct attempt 0. Prior complete quartet times were 544/578 s; the four historical unprofiled directories together occupied 57,100,790 bytes. Storage destination `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/d10qov3-rank2-rank4-same-device`. SDK dry-run and actual request excluded the previous node; current machine's NFS source `100.96.128.195:/data/ycfeng:/data/ycfeng`. Native reference `1ea85bef-f681-41c4-a56b-c581c2b82b3d` is unchanged.

```bash
A=/data/ycfeng/tmp/t10-same-node-r2-r4
D=/data/ycfeng/tmp/t10-r4-probe-dec10
T=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
(cd "$A" && ./launch.sh seal && ./launch.sh preflight)
# Historical submission; unique attempt is consumed, do not re-submit.
(cd "$A" && ./launch.sh submit --approved-sha256 fc88dae17b017522f5e053104a8c381341f5fb5ca332342aa7d815b9a50c5313 --decision-ref "$T/requirements.md#T10-R24")
```

**Earlier CPU-only probe design and scope (superseded; the original `cpu_check.py` and `probe_rank4_host.py` are together under `superseded/` in the evidence bundle):**

The last eight-rank rep0 replay predicts 850.350 ms against a native 667.745 ms (+182.605 ms, +27.35%). Its 10% ceiling is 734.520 ms. No evidence from this single-rank diagnostic counts as another formal repetition. The frozen workload uses 1 physical H800 for logical rank 4 of 8, 5 warmup + 10 measured ordinals, with the original rank-specific weights, optimizer/RNG state, operands, schedule and training arguments. The preselected forward is rank 4, ordinal 12, stage 1, steady, batch 63. Different invocations have different CMD UIDs.

**Bound on a rank-local fix.** The confirmed PP dependencies permit a lower bound using only unchanged compute and local/PP order. Drop rank 4 and every dependency on it; keep the other seven ranks and omit all transport, waits and finalize. The ten floors in ms are 732.450, 809.580, 799.000, 766.810, 795.530, 809.350, 862.400, 723.010, 732.030 and 725.470. Median **781.170 ms**, still 46.650 ms above the ceiling. The intact pairs 0→4 and 2→6 separately establish median floors of 822.890 and 749.630 ms. A correction confined to either pair cannot qualify the case. This is a necessary condition, not an estimate of any repaired step. The unrestricted calculation independently reproduces all ten previously verified floors within 0.001 ms.

**Decision rule set before device results.** Compare three original modes, `on`, `nvtx`, and `on_nvtx`, each with and without the sidecar. Keep all six invocations on one device. For the selected call in a profiled replay, align two bracketed NVTX timestamps with the process monotonic clock. Clip and union the intervals on the training thread, retaining uncertainty at their edges. Display separately (1) bookkeeping around entering and leaving replay I/O plus the metadata compute marker, (2) the actual I/O body, and (3) the rest of the parent. Intersect with the gaps between kernel launch APIs and subtract the observed CUDA API union. Also compare with the original marked replay-I/O intervals so their bodies cannot be counted as wrapper work. Wall and thread CPU are separate observations; their difference does not identify the blocking mechanism. Unprofiled `on` has only wall/CPU/command duration, no per-launch gap reconstruction.

Compare the independently executed probed and untouched profiled contrast; record control vs probe changes at the selected call. A profiled gap contrast with a reversed sign or one smaller than the observed run/probe shifts is unstable. A conservative same-parent candidate coverage upper bound smaller than a reproduced gap excess can exclude these sites as the full explanation for this call. A large intersection is a candidate only; causal claims require a controlled intervention and fresh matched inputs. No cross-invocation subtraction into an unprofiled trace, no arbitrary multiplier, and no re-running a case just to get a better comparison. Six sequential children do not estimate statistical variability across machines or all ranks.

**CPU verification.** Python 3.12.13, original `megatron/profiler/cmd.py` SHA-256 `002237bd759720c90759d3233fadbb50919881359e502b21dd4934f5feb5adf1`. The diagnostic loads this pinned source in memory. A synthetic CUDA event exercises the actual CMD context, decorated metadata collective and nested replay contexts; each mode yielded two triples of entry/body/exit, training-thread records only, and the marker exactly when timing is on. Unprofiled mode emitted zero anchors; both profiled modes emitted two. This verifies the boundaries and dispatch, not GPU behavior.

```bash
D=/data/ycfeng/tmp/t10-r4-probe-dec10
S=/data/ycfeng/tmp/t10-e2e-pAUSqT
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /data/ycfeng/envs/megatron-core020-cu130/bin/python -B "$D/cpu_check.py"
timeout 60s systemd-run --user --scope --quiet -p MemoryMax=30G /usr/bin/python3 -B "$D/untouched_ranks.py" "$S"
```
