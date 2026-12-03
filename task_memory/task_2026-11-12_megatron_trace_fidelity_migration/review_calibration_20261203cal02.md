# Independent measured-result review: calibration 20261203cal02

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Completed one bounded, independent review of the authenticated actual calibration, its native witness, precision allowances, ownership evidence, recomputation, and negative disposition. No source, threshold, registry, task-status, or Git change. |

## Findings and publication disposition

**no_findings.** No actionable defect was established in the measured-result report or its disposition within this review's scope. Genuine measurement refusal is not a review defect.

**Suitable for publication as an honest negative calibration result, subject to lead acceptance and publication.** Acquisition and deterministic analysis completed; the frozen precision requirement failed. This result does **not** support clock-v2 registration, does **not** establish Criterion 7, and does **not** authorize policy selection, the spending gate, or a formal operand store. The provisional 250,000 ns comparison is not an approved replacement ceiling.

The review target is the complete `test_report_2026-12-03_calibration_20261203cal02.md`, SHA-256 `d780f6dd150d3b8b033a0598ba1816ecfb8aaaaa36fb4e7b8648ecdad92bbb40`. Its numerical tables, conservative-bound interpretation, early-refusal semantics, and remaining gates are consistent with the retained evidence inspected below.

## Scope and authority

- `WB=/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer`, verified HEAD `dad365372c5fd7fc6591f9aa89cb11677815aa5c`.
- `T=task_memory/task_2026-11-12_megatron_trace_fidelity_migration`.
- `R=/data/ycfeng/tmp/calibration_20261203cal02`; `A=R/analysis`; review scratch is `R/review`.
- Read the applicable agent instructions; the authoritative requirements, plan, Ticket 05, and latest progress in sibling `trace-fidelity-cp2-consolidation`; WB's CPU preflight and complete measured-result report; and the relevant existing producer, reader, rule, clock, and analysis scripts. The current requirements were reread before completion. C source was neither imported nor reviewed. Its merge and the completed runtime-fix/r20/r12 reviews were not reopened.
- The lead's independently verified platform facts are accepted as supplied evidence, not reverified here: job `exp-1203-190149-672917`, `Succeeded` at the 11:23:02Z check, personal creator `i-fengyicheng`, nonpreemptible `codesign-default`, one 8-H800/64-CPU/250-GiB replica, pinned image and source NFS `100.96.128.195`; container 11:06:09Z–11:08:30Z, exit 0/no restarts on `gpu-h800-0526`; owner exited 0 and absent; all 1,845 source pins unchanged and released. The eight-H800/PCI `0x232410DE`/driver `570.124.06`/Nsight `2024.4.2.133` inventory remains bound to this acquisition.
- No platform, authentication, network, SSH, installation, GPU, external advisor CLI, delegation, Git mutation, or production edit was performed. The original failed `20261202cal01` remains failed and untouched; this review did not independently repeat its historical verification. This file is the only durable repository report written by the reviewer. Diagnostic scripts and execution receipts are confined to review scratch.

## 1. Authentic identity and complete planned denominators

**PASS for the actual calibration's identity and retained coverage.** Streamed SHA-256 checks independently matched all **42/42** archive files and **39/39** analysis-manifest entries. The manifest hashes are respectively `5e791dda49a0e8130ac5e02b4d5a4ca88e857b9013efb2c7bb8735039d6c09af` and `ae3e4386f8f27d4c78b14dd151547722ff326dd86a76a439e2193ef3356b632a`.

The reviewer hashed the actual owner plan file independently. Its digest is `07124e1aa438878895ef33c74f00ed8aec615a0243e0e1d932e927f5682ce39c`, matching the receipt's matrix digest, inventory plan digest, and witness plan digest. The CPU preflight separately identifies plan-only stdout. Their equal digests do not make stdout identity a general substitute for owner-file verification.

| Bound artifact | Independently verified SHA-256 |
| --- | --- |
| `WB/T/target_dense_te_cp2_s4096_pp4_det_late_peer_submission_20261203cal02.json` | `db21928f0aea203683ee8813ec1674fe1086f348c0eba4134d76386c1da0eb66` |
| `WB/T/target_dense_te_cp2_s4096_pp4_det_late_peer_profiles_20261203cal02.json` | `c351fcdd612e758dd3eb0df0423bdbc67fcc19f5c7847b6f40deb8646f3dee15` |
| `A/target_dense_te_cp2_s4096_pp4_det_late_peer_witness_20261203cal02.json` | `d3fe0cd08d2e5bbb19c622887589407d850894f48c3a448534aae9f349bcd9c6` |

The local and archived profiles inventory bytes are identical. The witness embeds the exact owner plan; every plan field agrees with the submission, and run `17e280b63d2d5480aae695fe0cc3d12c` agrees across plan, receipt, inventory, and all eight completed child reports. The witness's inventory, receipt, rank settings, and per-rank raw hashes agree with those originals. The content seal remains `02bedfad5f88039d78bc16be20b10afbdc2674970eecc3cf7ade651801fa7c82`, distinct from the witness file digest.

Independent enumeration from the declared conditions, four stages, and invocation sites `[1,3,5,7]` reproduces all 48 plan entries exactly, including steps 5/6/7, microbatch 0, alternating receivers, and pairs `[0,1]`, `[2,3]`, `[4,5]`, `[6,7]`. Every slot retains both endpoint roles: **48/48 slots, 96/96 endpoints, 12/12 per rank**, with four endpoints per condition per rank. All **16/16 matched triples** remain, two per rank. No denominator was reduced to the subset with small errors.

All 96 producer blocks and issuer RAW observations agree with their witness rows. All marker RAW samples and sampler anchors agree with the producer JSON: **2,488 training markers, 2,392 held-out markers, 2,488 anchors**. The fixed alternating training/held-out protocol was inspected in `late_peer_native.py:166-252`; no post-measurement split was substituted.

## 2. Certificates, intervals, and endpoint coverage

**PASS for certificate presence and reproducible conservative arithmetic; FAIL for the required precision.** All 96 rows contain device ownership and both device and mixed-clock certificates, with no `unresolved`, `calibration_refusal`, or retained competing-dependency entry.

The reviewer independently rebuilt every row's compared timestamp set from its invocation, clock, signals, post/drain/join, wait APIs, device launches/extents, and completion bounds. All **6,720** timestamps equal the native `endpoint_ns` lists; the corresponding spans are covered by the RAW anchors and training-marker extent. All owned NCCL/role device activities lie between the completed first probe and the final probe. Minimum clearances are **574,588 ns** before work and **259,649 ns** after work. Those clearances establish retained coverage, not precision or continuous sampling of every instant.

The native replay verifies the mixed certificates against the same device probes, reconstructed endpoints, clock equations, and retained host chains (`late_peer_profile.py:1335-1426`). Independent review arithmetic also verifies every device allowance, final residual allowance, host-offset contribution, producer marker binding, and marker-constraint summary.

| Certificate allowance | Minimum ns | Median ns | Maximum ns | At most original 1,000 ns | At most provisional 250,000 ns, arithmetic only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same-device | 930 | 2,336.5 | 57,697 | 7/96 | 96/96 |
| Mixed host/device | 10,237 | 145,648 | 25,529,564 | 0/96 | 59/96 |
| Isolation | 15,066 | 151,530 | 25,540,582 | 0/96 | 59/96 |

Thus **96/96 mixed certificates exceed the original budget**, and **37/96 exceed even the provisional numerical comparison**. The reported per-rank extrema, medians, marker counts, stream IDs, and 250,000 ns counts are reproduced in `R/review/review_actual_v2.stdout.json`. The saved training/held-out bracket and residual-constraint statistics were independently recomputed from all 4,880 retained marker records and agree with the report's supporting artifact.

The same-device allowance is the maximum observed marker extent plus one nanosecond of export rounding. The 57,697 ns maximum therefore does not identify a 57,697 ns physical hardware clock tick. Likewise, the mixed and isolation values are conservative allowances under the declared 500 ppm envelope and native held-out expansion, not observed absolute offsets, endpoint durations, or guaranteed future-run bounds. Sampling completeness alone establishes neither a useful ceiling nor policy readiness.

### Direct check of the approximately 25 ms allowance

One narrow read-only SQLite inspection settled the interpretation of the worst actual certificate: rank 2, slot 20, `held3`. It used `mode=ro&immutable=1` and `PRAGMA query_only=ON`, selecting only its two retained runtime rows, correlated marker kernel, synchronization row, context mapping, and owned NCCL kernel. SQLite hash before/after remained `2acbc2a0d3a9be5c76bccb72bcea4541e06b8b5674d1f0b1e9fbe80c754ca7c0`.

- Runtime launch/fence rows **128155/128156**, correlations **676184/676198**, both result 0, match the witness exactly.
- Marker kernel row **26792**, device 2/context 1/private stream 169, has extent `[48504134972,48504135900]`: **928 ns**.
- Its API bracket is `[48478609764,48504141146]`: **25,531,382 ns**. Launch entry to device start is **25,525,208 ns**; device end to fence return is **5,246 ns**.
- The owned NCCL kernel on stream 35 ends at **48504133437**, **1,535 ns** before the marker begins. This ordering is observed, but it does not identify the CUDA scheduling cause.
- Direct integer interval arithmetic from this certificate's retained training RAW/API constraints and endpoints gives the pre-expansion envelope **`[-12151,21287]` ns**. Held-out contributions give **`[25515235,21]` ns**, with `held3` attaining the lower expansion. With the **2,177 ns** device allowance, the final residual is **`[-25529563,23485]` ns**.

Consequently `max(abs(residual)) + 1 = 25,529,564 ns`, and adding the **11,018 ns** host-offset width gives **25,540,582 ns**. The marker's SQL constraint **`[-25527385,7423]` ns** includes zero and a wide negative range; it does not locate a unique signed offset. This independently supports the report's explanation that weak held-out bracket information dominates the allowance. It does not establish a collector defect, a unique contention mechanism, or a 25 ms hardware-clock displacement.

## 3. Private-stream and Nsight ownership evidence

**Sufficient for the ownership claims actually made, with the stated lifecycle and perturbation limits.** Across all retained markers, the reviewer checked successful launch/fence results, common sampler TID within each endpoint, the sampler/issuer thread distinction within the same process, consistent device/context, and marker-stream separation from every owned model/NCCL stream.

The authenticated whole-capture SQL inventory reports exactly the expected **4,880 `spin_kernel`** records on the private streams, zero memcpy/memset there, and one type-3 stream synchronization with sentinel event `4294967295` per marker. It agrees with all per-rank witness marker counts and contexts. The reader's actual ownership path was inspected at `late_peer_profile.py:1027-1065,1115-1179`; it binds successful launch correlations and fence targets rather than inferring ownership from the kernel name alone.

The direct rank-2 check confirms the relevant exporter detail: the synchronization row says device 0, while process **913**, context **1** maps to physical device **2**, agreeing with the actual correlated kernel. Device zero is not interpreted as eight ranks executing on one GPU. Other ranks' whole-capture inventories were authenticated and cross-checked against the witness, not independently re-queried in this review.

`late_peer_native.py:116-129` establishes native nonblocking stream creation outside the Torch pool and destruction after collection. The retained lifecycle inventory lacks enough handle arguments to independently pair one specific create/destroy call. The report correctly labels that detail as source-established. Marker fences are off the measured model lanes, but `CalibrationSampler.start` waits for initial sampling acknowledgement, and private-stream execution can be delayed by the workload. No perturbation-free or fully nonblocking-instrumentation claim follows.

## 4. Exact recomputation and faithful negative disposition

One fresh execution of the **existing native `--recompute`**, under the pinned WB paths, completed in **4.779932 s**, exit **0**, peak RSS **73,100 KiB**, empty stderr. Its output is byte-identical to both retained extraction and executor recompute outputs; all parsed values equal `witness.verdicts`. Output SHA-256 is `0ec08a0fefbd18606d9e1b7dc0ec80db829fcd9f5b002c70eb0fe2fb50494baa`.

The native source-binding checks passed. The frozen spec bytes match their plan source pin. All decision fields match current registration exactly; the only spec difference is the permitted extension of `excluded_runs` by `20261126cp2s4096pp4detformal`. The checked reader, clock, rule, producer, and frozen-spec files show no working-tree difference from `dad3653`. No unseen change to the evaluated 1,000 ns requirement is evidenced. The reviewer did not mutate any threshold or registry and did not run an alternate-threshold evaluation.

The disposition preserves the rule's actual order of decisions (`late_peer_rule.py:361-429,503-553`):

- **16/16 triples** refuse exactly `host/device clock error exceeds budget` at **1,000 ns**.
- **0/16** prove isolation; `isolated=false` is lack of proof under these allowances, not observed interference.
- **16/16 `sham_passed` values are null**, because the precision refusal occurs before sham selection; these are not measured sham failures.
- Lane, host-hold, and post-hold remain unselected. Same-device endpoint classification retains **89/96** over-budget refusals and **7/96** classified observations. The generic missing-or-over-budget message is correctly interpreted as over-budget here because the certificates exist.
- No rank qualifies serial service. A lack of definite kernel intersections under this uncertainty is not proof of serial issue.

The separately retained executor receipts show the original 60-second extraction attempt timing out with exit 124, followed by one unchanged native extraction completing in **132.729 s**, peak **259,736 KiB**, under the justified 300-second bound. The retained actual cardinalities/query plans support the reported scan cost. This review did **not** repeat extraction, runtime-fix tests, broad suites, historical mutation campaigns, or hypothetical SQL experiments.

**Clock-v2 registration: NO.** The record does not establish a useful transferable ceiling. Merely adopting its observed maximum would also violate the unchanged design inequality `4 * clock_error_ns < 1,500,000 ns`; the maximum integer ceiling allowed by that inequality is 374,999 ns, not a new approved threshold.

**Criterion 7: NO from this acquisition.** The purpose is `native-late-peer-calibration`, with `registered_policy_eligible=false`, independently excluding policy promotion even if a subset of observations were precise. Separate policy-eligible late-peer/sham/lane evidence and the matched clean native-plus-eight-replay screen, including its forward/backward/optimizer cells and 95% rule, remain absent. Formal operand/work/price/timing evidence remains separate, as do deterministic and default-kernel receipts. Track A's accepted negative result still supplies no qualified transport bound. This review leaves Ticket 05 at the lead-recorded **5/9**, with Criteria 2, 6, 7, and 9 open.

## 5. Review commands, evidence, and limits

Environment: P `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, **Python 3.12.13**, SQLite **3.50.4**. A small JSON comparison used Q `/data/ycfeng/tmp/stepmind-env/bin/python` (supplied Python 3.10.6 runtime). All memory-heavy Python reads used a **60-second** timeout and **30-GiB** user scope, scratch CWD, no bytecode writes, and no C or local target-Megatron namespace on `PYTHONPATH`.

The successful execution commands were:

```bash
WB=/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer
H=$WB/tests/integration/megatron_fidelity
R=/data/ycfeng/tmp/calibration_20261203cal02
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
cd "$R/review"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH="$H:$WB/megatron-sim-engine:$WB/tests/performance"

systemd-run --user --scope -p MemoryMax=30G "$P" -B \
  "$R/analysis/run_cpu_command.py" "$R/review/native_recompute" timeout 60s \
  "$P" -B "$H/report_late_peer.py" \
  --recompute "$R/analysis/target_dense_te_cp2_s4096_pp4_det_late_peer_witness_20261203cal02.json"
cmp "$R/review/native_recompute.stdout.json" "$R/analysis/native_extract_300s.stdout.json"

systemd-run --user --scope -p MemoryMax=30G "$P" -B \
  "$R/analysis/run_cpu_command.py" "$R/review/review_actual_v2" timeout 60s \
  "$P" -B "$R/review/review_actual.py"
systemd-run --user --scope -p MemoryMax=30G "$P" -B \
  "$R/analysis/run_cpu_command.py" "$R/review/review_worst_bracket" timeout 60s \
  "$P" -B "$R/review/review_worst_bracket.py"
```

These commands have already run; the exclusive-output runner prevents overwriting their retained receipts. The initial manifest check used inline standard-library Python under the same scope and timeout, splitting each checksum line into expected digest/path and streaming each referenced file in 1-MiB chunks. It produced 42/42 and 39/39 matches, including the requested report and witness identities.

| Review check | Expected result | Observed result |
| --- | --- | --- |
| Native recompute | Exact original decisions and bytes | PASS, 4.780 s, exit 0; `native_recompute.execution.json` |
| Independent identity/count/arithmetic checks | Full denominators, producer bindings, unchanged budget, exact reported allowances | PASS, 0.318 s, exit 0; `review_actual_v2.execution.json` |
| Worst-bracket arithmetic and narrow actual SQL | Exact residual expansion and retained raw rows | PASS, 0.282 s, exit 0; `review_worst_bracket.execution.json` |
| Input preservation | Original report/witness hashes unchanged; no SQLite sidefiles | PASS; final hashes equal the review targets, and no WAL/SHM/journal files found |

A reviewer-only initial assertion incorrectly required byte-for-byte equality of all spec fields, including exclusions. It stopped before the measurement checks with exit 1 in 0.251 s. Inspection identified only the allowed additional acceptance-run exclusion; the final check verifies exact equality of every decision field and explicitly checks that added exclusion. The original `review_actual.execution.json` and stderr remain preserved. This was a review-check assumption error, not a native data defect or a threshold relaxation.

Scratch script identities: `review_actual.py` SHA-256 `d952adda5f64195c89cf0f32f771598f9a656df59798bd9d9e22a6ff73dd0259`; `review_worst_bracket.py` SHA-256 `3e3635e7a46787b450ba8b40b946c83737d45c21c3b4e26d3548f885549ddc06`. Their successful output hashes are respectively `f718c87396c02ce7e7f4239202092ff8655819b80a7782ec0dce1d96a0c89d9b` and `3d817e8eaed132b14b7431518d84a64f09410177c4163561698ef6382d51958a`.

Verification limits: the raw `.nsys-rep` files were authenticated, not re-exported. The full SQLite extraction and all-rank whole-capture SQL inventory were not rerun; native replay validates the sealed retained evidence, supplemented by one targeted raw-SQL check. Platform/source-release facts remain lead-owned. The declared drift model and native marker-extent allowance were assessed as implemented bounds, not independently characterized hardware metrology. Scheduler cause, future-run transferability, perturbation magnitude, formal timing accuracy, C integration, and Track A transport qualification remain outside what this result establishes. No simulation prediction-versus-actual comparison was performed.

## Completion self-check: check-progress

### 1. Planned completion

**Summary: PASS 4 | BLOCKED/FAILED/SKIPPED 0 | TODO 0 for this bounded review assignment.** PASS here records completion, not lead acceptance of a clock bound.

| Assigned subtask | Status | Evidence |
| --- | --- | --- |
| Establish authoritative scope and authentic actual identities | PASS | Current C task records, complete WB report, 42/39 manifest checks |
| Assess all planned endpoints, certificates, and ownership claims | PASS | Independent 96-row/4,880-marker check and targeted rank-2 SQL |
| Verify exact native recomputation and negative interpretation | PASS | One byte-identical native replay; unchanged 1,000 ns refusal |
| Deliver one durable review with explicit limits | PASS | This report; no other repository writes |

The broader Ticket 05 remains in progress at 5/9; this review does not change its status. The mainline remains `05 -> {06,07} -> 08 -> 04`. The review frontier is complete and returns to the lead for disposition.

### 2. Drift detection

**Verdict: no drift in the bounded review window, from assignment through this report.**

| Pattern | Verdict | Evidence |
| --- | --- | --- |
| D1 Tooling polish | CLEAR | Only measurement-specific scratch checks; stopped after the actual claims were settled |
| D2 Retry loop | CLEAR | One diagnosed exclusion-check correction; no repeated native extraction or repair loop |
| D3 Side quest | CLEAR | No C source review, historical review reopening, or new collector design |
| D4 Stalled frontier | CLEAR | Explicitly bounded independent review; other tracks remain lead-owned |
| D5 Gold-plating | CLEAR | One requested durable report, no implementation or additional acceptance criterion |
| D6 Analysis sprawl | CLEAR | Investigation terminates in a publication recommendation and explicit negative gates |
| D7 Off-route | CLEAR | No platform action, threshold change, policy promotion, or Git mutation |

Document checks S1–S6 found no new actionable defect for this assignment: the current dependency edge is retained; the measurement blocker belongs to Ticket 05; a failed precision result remains reportable rather than an unreachable success requirement; the review has finite inputs and completion criteria; pending lead acceptance is not silently relabelled complete; and this measured-result slice remains distinct from C integration and prior source closure.

### 3. Route correction

**Branch A: the governing scope and criteria remain sound; no document edits are required from this reviewer.** No drift behavior requires stopping. The applied route is to end the review now and hand this negative result to the lead. The lead owns acceptance, any task-record reconciliation, and publication. No collector revision, GPU retry, new ceiling, or registry entry is proposed or authorized by this report.

### 4. Three points requiring attention

1. Complete acquisition and endpoint coverage coexist with failure of the required precision; retain both facts.
2. Clock-v2 and Criterion 7 remain unsupported; separate clean/formal/lane evidence and Track A transport bounds remain necessary.
3. The current report is suitable as a negative publication, while final acceptance and external publication remain with the lead.
