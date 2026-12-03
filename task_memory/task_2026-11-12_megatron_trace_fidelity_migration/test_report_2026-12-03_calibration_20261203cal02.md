# Actual Track B calibration 20261203cal02: CPU extraction and measurement

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Extracted the authenticated completed calibration with the unchanged native reader, reproduced its verdicts, and recorded complete coverage and genuine clock-budget refusals. No source, threshold, registry or task-status change. |

## Result

**Collection and deterministic extraction: PASS. Required clock precision: FAIL.** The native reader retains all **48/48 planned slots, 96/96 endpoint observations and 16/16 matched triples**. Every endpoint has device ownership, a same-device certificate and a mixed-clock certificate; there are no malformed/missing calibration blocks or unresolved extracted rows. All 16 matched triples nevertheless refuse with the exact reason **`host/device clock error exceeds budget`**.

The unchanged 1,000 ns budget admits 7/96 same-device certificates and 0/96 mixed or isolation certificates. The provisional 250,000 ns value would cover 96/96 same-device certificates but only **59/96** mixed/isolation certificates, by numerical comparison alone. No alternate-threshold policy evaluation was performed. Neither value is registered or changed here.

The largest `host_gpu_error_ns` is **25,529,564 ns**. This is the reader's conservative error allowance derived from a residual interval, **not an observed absolute clock offset and not an endpoint duration**. Its expansion is dominated by a weak held-out marker bracket during a real long launch-to-device delay; Section 5 gives the exact decomposition. The measured record does not support a transferable ceiling usable by the unchanged decision rules. No median, scaled maximum or arbitrary margin is proposed.

Purpose remains `native-late-peer-calibration`; `registered_policy_eligible=false`. Exit 0 does not establish Criterion 7, a lane policy, a clock-v2 registration or spending approval. This is an execution/analysis report, ready for **one separate bounded measured-result review**.

## 1. Scope and authenticated inputs

Source checkout: `/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer` (WB), lead-supplied HEAD `dad3653`. The authoritative requirements, current plan and Ticket 05 were read from sibling `trace-fidelity-cp2-consolidation` (C). No C code was imported or edited; its integration merge was left alone. WB's `calibration_cpu_preflight_20261203cal02.md`, `review_calibration_runtime_resolution_2026-12-03.md`, `tests/integration/megatron_fidelity/LATE_PEER.md`, and actual producer/reader/clock interfaces were inspected.

The lead independently authenticated acquisition and release at 11:23:02Z: job `exp-1203-190149-672917`, creator `i-fengyicheng`, `Succeeded`, nonpreemptible `codesign-default`, one 8-H800/64-CPU/250-GiB replica, pinned image and local NFS `100.96.128.195`. Container execution was 11:06:09Z–11:08:30Z with exit 0/no restart on `gpu-h800-0526`; launcher exited 0 at 11:08:35Z and both owner processes were absent. All 1,845 frozen source hashes were independently verified unchanged and released. These are **lead-provided verified platform facts**, not platform operations repeated by this analyst.

Lead-authenticated inventory: eight actual H800 cards, PCI `0x232410DE`, driver `570.124.06`, Nsight `2024.4.2.133`, all eight child reports `execution_completed=true`. Native readbacks used Torch `2.11.0+cu130`, CUDA `13.0`, TE `2.20.2`, NCCL build/runtime `2.28.9`, deterministic TE attention and `CUDA_DEVICE_MAX_CONNECTIONS=1`. Rank CPU readbacks are OMP/MKL/Torch 8 and affinity count 64. This analysis does not measure a different CPU-placement regime.

Run: `17e280b63d2d5480aae695fe0cc3d12c`; marker: `20261203cal02`; case: `dense_te_cp2_s4096_pp4_det`. Local read-only archive:

```text
/data/ycfeng/tmp/calibration_20261203cal02/archive
```

Original personal-cloud archive, referenced only (not accessed in this task):

```text
/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_s4096_pp4_det_late_peer_20261203cal02
```

All 42 archive files had already matched the independent remote manifest. After analysis, `sha256sum -c ../archive.remote.sha256` again reports **42/42 OK**, exit 0. All eight SQLite hashes also matched the inventory before and after the targeted ownership inspection. No SQLite journal/WAL/SHM file exists. Native extraction opens `mode=ro&immutable=1`; additional targeted queries used that URI plus `PRAGMA query_only=ON`.

Let `T=WB/task_memory/task_2026-11-12_megatron_trace_fidelity_migration` and `R=/data/ycfeng/tmp/calibration_20261203cal02`.

| Input | SHA-256 |
| --- | --- |
| `T/target_dense_te_cp2_s4096_pp4_det_late_peer_plan_20261203cal02.json` | `07124e1aa438878895ef33c74f00ed8aec615a0243e0e1d932e927f5682ce39c` |
| `T/target_dense_te_cp2_s4096_pp4_det_late_peer_submission_20261203cal02.json` | `db21928f0aea203683ee8813ec1674fe1086f348c0eba4134d76386c1da0eb66` |
| `T/target_dense_te_cp2_s4096_pp4_det_late_peer_profiles_20261203cal02.json` | `c351fcdd612e758dd3eb0df0423bdbc67fcc19f5c7847b6f40deb8646f3dee15` |
| `R/archive.remote.sha256` | `5e791dda49a0e8130ac5e02b4d5a4ca88e857b9013efb2c7bb8735039d6c09af` |
| `R/platform_verified.json` | `57bbadfd3fd31b098cd809625681da891b084b588b6cffcc39905465363205ce` |

The owner plan-file digest above was independently computed from its actual file bytes, rather than inferred from plan-only stdout. It happens to equal the 339,036-byte stdout digest and `receipt.matrix_sha256`; the identical hash is an observed identity, not a conflation of provenance.

The failed `20261202cal01` and all its records were untouched. No dataset preparation, full input validation, installation, conda activation, GPU/platform/network/SSH action, Git mutation, source/config/test/registry edit, recursive delegation or broad suite was performed.

## 2. Native execution, resource bound and consistency

CPU interpreter P is `/data/ycfeng/envs/megatron-core020-cu130/bin/python`: **Python 3.12.13**, SQLite **3.50.4**, Linux `5.10.25-nvidia-gpu-x86_64`, glibc `2.35`. No nonexistent version-suffixed interpreter was used. Q `/data/ycfeng/tmp/stepmind-env/bin/python` is Python 3.10.6 and was used only for lightweight JSON inspection. The native reader and recompute both ran under P; no pytest or target Megatron import path was needed.

Exact environment and successful native commands:

```bash
WB=/data/ycfeng/sc26-reproduce/.worktrees/t05-late-peer
H=$WB/tests/integration/megatron_fidelity
T=$WB/task_memory/task_2026-11-12_megatron_trace_fidelity_migration
A=/data/ycfeng/tmp/calibration_20261203cal02/analysis
P=/data/ycfeng/envs/megatron-core020-cu130/bin/python
cd "$A"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH="$H:$WB/megatron-sim-engine:$WB/tests/performance"

systemd-run --user --scope -p MemoryMax=30G "$P" -B \
  "$A/run_cpu_command.py" "$A/native_extract_300s" timeout 300s \
  "$P" -B "$H/report_late_peer.py" \
  --plan "$T/target_dense_te_cp2_s4096_pp4_det_late_peer_plan_20261203cal02.json" \
  --profiles /data/ycfeng/tmp/calibration_20261203cal02/archive \
  --output "$A/target_dense_te_cp2_s4096_pp4_det_late_peer_witness_20261203cal02.json"

systemd-run --user --scope -p MemoryMax=30G "$P" -B \
  "$A/run_cpu_command.py" "$A/native_recompute" timeout 60s \
  "$P" -B "$H/report_late_peer.py" \
  --recompute "$A/target_dense_te_cp2_s4096_pp4_det_late_peer_witness_20261203cal02.json"

cmp "$A/native_extract_300s.stdout.json" "$A/native_recompute.stdout.json"
```

`run_cpu_command.py` only runs the supplied subprocess and retains argv, stdout, stderr, exit status, elapsed time and child `getrusage` values. It does not alter reader functions. Native `report_late_peer.py` itself verifies source bindings, seals the witness, and calls its pinned-child replay. The explicit `--recompute` adds a fresh native replay invocation without opening raw profiles.

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Initial native extraction, 60 s bound | Finish or retain bounded failure | Exit 124 at 60.015 s; user/system 50.309/8.423 s; peak RSS 236,300 KiB; no stderr or witness | Timeout retained |
| Runtime diagnosis | Identify actual work before extending time | 4,880 GPU markers; 165,983–187,525 runtime rows and 33,342–37,670 kernel rows/rank; actual marker query plans show full-table scans | PASS |
| Unchanged native extraction, 300 s bound | Complete witness with original denominators | Exit 0 in **132.729 s**; user/system 114.546/17.368 s; peak RSS **259,736 KiB** | PASS |
| Native recompute | Reproduce stored decisions | Exit 0 in **4.815 s**; peak RSS 73,096 KiB; empty stderr | PASS |
| Extraction/recompute comparison | Same bytes and same witness verdicts | `cmp` exit 0; parsed outputs also equal `witness.verdicts` | PASS |
| Archive after analysis | Every original hash unchanged | 42/42 OK; no SQLite sidefiles | PASS |

The initial `/usr/bin/time -v` wrapper was unavailable (`/usr/bin/time: No such file or directory`, exit 127); the reader did not start in that attempt. Its stderr remains in `A/extract.stderr.txt`. The standard-library runner replaced only the missing command-measurement facility. A first lightweight SQL inventory assumed an optional DRIVER table existed and stopped with `sqlite3.OperationalError: no such table: CUPTI_ACTIVITY_KIND_DRIVER`; actual exports have runtime rows and no DRIVER table. The corrected inventory records that absence explicitly and completed in 0.140 s. These are auxiliary invocation/inspection failures, not native collection defects. No native refusal was suppressed.

Additional bounded commands used the same runner, P, scratch cwd and 30-GiB scope:

```bash
# Each command was passed as the runner's child argv.
timeout 60s "$P" -B "$A/inspect_runtime.py"
timeout 60s "$P" -B "$A/summarize_witness.py"
timeout 60s "$P" -B "$A/inspect_stream_ownership.py"
```

Witness summarization completed in 0.628 s, peak 70,444 KiB. Targeted ownership queries completed in 1.176 s, peak 107,100 KiB. Their execution receipts retain exact command lines. The summarizer consumes only the native witness and uses the existing `late_peer_rule.raw_intervention` for its RAW interval report; it is not a second SQLite extractor or a new policy reader. A lightweight ad hoc inspection initially selected a nonexistent rank/slot combination and raised `StopIteration`; subsequent diagnostic selection used the actual maximum certificate. It made no artifact or input change.

## 3. Producer coverage and ownership

- **48/48 slots**, exactly two endpoint observations per slot, **96/96 total**. Each of eight ranks has **12/12** endpoints: four per condition and six each as receiver/peer. There are two matched triples per rank, **16/16 total**, across all four actual CP pairs.
- All **96 producer calibration blocks** and **96 issuer RAW observations** are present. There are **2,488 training markers**, **2,392 held-out markers** and **2,488 sampler RAW anchors**. This is the producer's alternating within-slot training/held-out protocol, not a retuned split or formal timing window.
- The native certificate covers **6,720 actual comparison timestamps**. All 96 device certificates bracket every retained owned NCCL/role activity: minimum first-probe-end to first-work-start clearance is **574,588 ns**; minimum last-work-end to final-probe-start clearance is **259,649 ns**. These are coverage clearances, not clock precision estimates.
- **96/96** rows retain `device_ownership_proven=true`, `device_calibration` and `calibration`; **0** `calibration_refusal`, **0** `unresolved`, and **0** retained competing dependencies. No actual export reports lost/dropped activity in the diagnostic rows inspected. Complete coverage does not imply sufficient precision.

| Rank | Training / held-out markers | Private marker stream | Owned model/NCCL streams | Same-device max ns | Mixed median / max ns | Isolation max ns | Mixed and isolation <=250,000 ns |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 0 | 323 / 311 | 171 | 7, 27, 39 | 3,905 | 55,735.5 / 24,837,902 | 24,844,632 | 8/12 |
| 1 | 293 / 281 | 171 | 7, 27, 39 | 4,385 | 945,862.5 / 25,161,939 | 25,169,373 | 5/12 |
| 2 | 312 / 300 | 169 | 7, 27, 35 | 3,617 | 107,520 / 25,529,564 | 25,540,582 | 10/12 |
| 3 | 307 / 295 | 169 | 7, 27, 35 | 5,249 | 291,935 / 6,656,327 | 6,667,275 | 6/12 |
| 4 | 314 / 302 | 169 | 7, 27, 35 | 57,697 | 88,545.5 / 5,568,961 | 5,581,806 | 9/12 |
| 5 | 313 / 301 | 169 | 7, 27, 35 | 4,193 | 151,296 / 5,394,435 | 5,405,206 | 8/12 |
| 6 | 308 / 296 | 173 | 7, 27, 43 | 5,601 | 1,246,679 / 24,936,505 | 24,942,195 | 3/12 |
| 7 | 318 / 306 | 173 | 7, 27, 43 | 3,169 | 94,472.5 / 5,639,536 | 5,649,605 | 10/12 |

Stream numbers are local to each process/context and are not cross-rank identities. In each rank, all marker probes use one distinct sampler TID in the issuer's process, context 1 and the rank's actual physical device; the sampler TID differs from the invocation/clock/post TID. The native reader proves successful launch ownership, correlated marker kernels and stream-fence targets. All **4,880** marker launches are `cudaLaunchKernel_v7000`, all **4,880** fences are `cudaStreamSynchronize_v3020`, and every retained API result is 0.

Targeted whole-capture SQL checks find exactly the expected marker count on each private stream, exclusively `spin_kernel`, with **zero memcpy/memset** on that stream. Synchronization rows are type 3, the same context/stream, sentinel event `4294967295`, and exactly one per marker. Exported synchronization `deviceId=0` is resolved through the native process/context map; the actual executing devices are 0–7, not eight copies of device 0.

Thus the observed marker fences are **off the measured model lanes** and on the separate sampler thread; no marker fence is attributed to the model issuer. This is not a claim that instrumentation is perturbation-free: `CalibrationSampler.start` waits for an initial series acknowledgement before entering the invocation, and a private stream can still experience execution delays under the workload. The producer source creates a nonblocking native stream outside the Torch pool and destroys its handle after collection. The actual runtime lifecycle rows report successful calls, but this export does not expose enough stream-handle arguments to independently pair a particular create/destroy call; that lifecycle detail remains source-established, not inferred from call counts.

## 4. Precision, residuals and unchanged refusals

The following are **native certificate allowances**, not point estimates of physical clock offsets or hardware timer ticks. In particular, the reader's `gpu_resolution_ns`/`same_device_error_ns` uses the maximum observed short-marker device extent plus 1 ns of export rounding. A long marker increases that allowance; it does not prove that the GPU clock itself has that tick size.

| Native field | Count | Min ns | Median ns | Max ns | <=1,000 ns | <=250,000 ns (diagnostic only) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `same_device_error_ns` | 96 | 930 | 2,336.5 | 57,697 | 7/96 | 96/96 |
| `host_gpu_error_ns` | 96 | 10,237 | 145,648 | 25,529,564 | 0/96 | 59/96 |
| `isolation_error_ns` | 96 | 15,066 | 151,530 | 25,540,582 | 0/96 | 59/96 |

The mixed/isolation <=250,000 ns counts by condition are **24/32 undisturbed, 15/32 late-peer, 20/32 sham**. No failed or unknown endpoint is dropped. Medians describe this record only and cannot replace its required bounds.

Issuer NVTX clock bracket widths are **1,610–5,066 ns**, median 2,598.5 ns. The resulting `host_offset_ns` interval widths are **4,386–12,845 ns**, median 6,194.5 ns. Absolute host-offset values include the unrelated clock origins; they are not calibration errors. Native drift envelope is 500 ppm; producer `raw_resolution_ns=1` is the RAW clock resolution input, not device precision.

### Training and held-out observations

The retained marker-constraint artifact contains every probe, including the failures to meet the desired precision. These are causal residual *constraints*: for GPU extent `[x,y]`, API bracket `[a,b]` and native device allowance `g`, the SQL constraint is `[a-x-g, b-y+g]`. Such an interval can widen because a kernel waits after launch or a CPU fence returns late; it does not measure a unique signed offset.

| Observation | Training (2,488) min / median / max ns | Held-out (2,392) min / median / max ns |
| --- | --- | --- |
| Marker GPU extent | 895 / 927 / 5,248 | 895 / 897 / 57,696 |
| API launch-to-fence bracket width | 8,122 / 9,777 / 25,261,224 | 7,990 / 9,162 / 25,531,382 |
| RAW bracket width | 9,750 / 12,320.5 / 41,146,086 | 9,478 / 10,944.5 / 25,545,643 |
| API launch entry to GPU start | 4,960 / 6,318 / 25,245,138 | 4,815 / 5,805 / 25,525,208 |
| GPU end to fence return | 2,223 / 2,525.5 / 315,377 | 2,184 / 2,453.5 / 369,943 |
| Causal constraint lower endpoint | -25,248,147 / -8,119.5 / -6,264 | -25,527,385 / -7,567 / -6,043 |
| Causal constraint upper endpoint | 3,190 / 4,338 / 318,322 | 3,157 / 4,291.5 / 370,968 |

All native training/held-out consistency checks completed; none refused malformed brackets, missing coverage, or contradictory declared drift. However, successful consistency checking does not make broad held-out brackets precise. Across 96 endpoint certificates, `held_slack_ns[0]` ranges **0–25,515,235 ns** (median 17,237.5), and `[1]` ranges **0–367,375 ns** (median 49,498.5). This uncertainty remains charged in the native bound.

### Cross-rank observations and refusals

Using the existing native `raw_intervention` on all 16 triples, every peer-gate RAW lower bound exceeds the declared 25,000,000 ns: the smallest lower bound is **25,057,024 ns**, and the largest upper bound is **25,122,692 ns**. The cross-rank RAW interval for remaining time at the receiver's post has widths **8,339–12,626 ns**. This is a specific host-to-host comparison, not mixed host/device precision or a global cross-rank GPU accuracy claim. All intervals and original slots are retained in the measurement artifact.

The native mixed-device isolation allowance remains as high as 25,540,582 ns, so the original rule proves **0/16 isolated triples**. `isolated=false` here means the required bound cannot establish isolation, not that actual overlapping disturbances were demonstrated. All **16/16 `sham_passed` values are null**, not a measured sham failure: the clock-budget refusal occurs first. Lane, host-hold and post-hold decisions remain unselected.

At the original 1,000 ns budget, **89/96** device endpoint observations retain `missing or over-budget same-device calibration`; the certificates exist, so the evidenced cause is over-budget. The remaining **7/96** are classified. They contain **zero definite kernel/kernel intersections** and eight definite memory/kernel intersections across six endpoints. Native `serial_sum_falsified=false` on all ranks does **not** qualify serial service; all ranks retain `serial_policy_qualified=false`. The calibration purpose independently forbids policy promotion even for the seven classified endpoints.

## 5. What the approximately 25 ms value means

The worst mixed certificate is **rank 2, slot 20**, receiver in a late-peer trial against rank 3. Existing fields:

| Field | Exact ns value |
| --- | --- |
| `span_ns` | `[48477265253, 48504305180]` |
| Span duration, for comparison only | `27,039,927` |
| `residual_ns` | `[-25529563, 23485]` |
| Residual interval width | `25,553,048` |
| `held_slack_ns` | `[25515235, 21]` |
| `gpu_resolution_ns` | `2,177` |
| `raw_resolution_ns` | `1` |
| `host_offset_ns` | `[29799535820477, 29799535831495]` (width `11,018`) |
| `host_gpu_error_ns` | `25,529,564` |
| `isolation_error_ns` | `25,540,582` |

The native `measured_bounds` equation is:

```text
residual.lower = min(training residual cones at actual endpoints) - held_slack.lower - gpu_resolution
residual.upper = max(training residual cones at actual endpoints) + held_slack.upper + gpu_resolution
host_gpu_error = max(abs(residual.lower), abs(residual.upper)) + raw_resolution
isolation_error = host_gpu_error + host_offset.width
```

The saved fields therefore identify the training-cone envelope **before held-out expansion and final device allowance** as **`[-12151, 21287]` ns**. The lower endpoint becomes `-12151 - 25515235 - 2177 = -25529563`; the upper becomes `21287 + 21 + 2177 = 23485`. Thus the roughly 25 ms result is dominated by **held-out bracket ambiguity**, not the 27.04 ms endpoint-span duration, not a 25 ms training-fit point residual, and not a demonstrated 25 ms hardware-clock displacement.

The actual held-out probe `held3` explains that weak bracket:

- GPU extent: `[48504134972, 48504135900]`, duration **928 ns**.
- API bracket: `[48478609764, 48504141146]`, width **25,531,382 ns**.
- RAW bracket: `[29848014428385, 29848039974028]`, width **25,545,643 ns**.
- Successful launch correlation **676184**, runtime row **128155**; successful stream fence correlation **676198**, row **128156**; device 2/context 1/private stream 169; sampler TID **281490294312179**.
- Observed launch-entry to GPU-start delay: **25,525,208 ns**; GPU-end to fence-return delay: **5,246 ns**.
- Its SQL causal residual constraint is **`[-25527385, 7423]` ns**, which admits zero and a wide negative range. The native held-out rule retains that weakness rather than treating a broad bracket as precise validation.
- The owned NCCL kernel is on stream 35 and ends at **48504133437**; this marker begins **1,535 ns later**. That ordering and delay are observed. Queue/resource contention under the selected workload is consistent with them, but this bounded analysis does not identify a unique CUDA scheduling cause or claim a collector defect.

The largest same-device allowance is a different observation: rank 4, slot 11, undisturbed `held4`, actual marker duration **57,696 ns**, producing the native **57,697 ns** allowance. It is retained, not trimmed.

**Consequence:** this archive supplies finite, reproducible conservative bounds, but does not independently establish a tight ceiling transferable to a future formal capture. Simply registering its observed maximum would also violate the unchanged design requirement `4 * clock_error_ns < 1,500,000 ns` (maximum integer ceiling 374,999 ns), before considering held-out generalization. No threshold or collector change is authorized or proposed as an implemented result here.

## 6. Artifacts and verification identities

All new analysis artifacts except this report are under:

```text
A=/data/ycfeng/tmp/calibration_20261203cal02/analysis
```

No raw log dump or SQLite was copied into the repository.

| Artifact under A | SHA-256 |
| --- | --- |
| `target_dense_te_cp2_s4096_pp4_det_late_peer_witness_20261203cal02.json` (14,505,824 bytes) | `d3fe0cd08d2e5bbb19c622887589407d850894f48c3a448534aae9f349bcd9c6` |
| `calibration_measurements_20261203cal02.json` (all 96 endpoint summaries, all 16 interventions) | `737c223a57884713682034f4d10dd849dc12e89f5fd3e62d76f2a29e7f710085` |
| `calibration_marker_constraints_20261203cal02.json` (all 4,880 probes) | `221314f8df496cac6f9e204d05bd8060e10a05b36e77a858a8aae2efb322e981` |
| `calibration_stream_ownership_20261203cal02.json` | `3e7421e3866f3a5911da5c6594e8924d02d22a86ff5fe68626a35176fb92d34b` |
| `native_extract_300s.stdout.json` | `0ec08a0fefbd18606d9e1b7dc0ec80db829fcd9f5b002c70eb0fe2fb50494baa` |
| `native_recompute.stdout.json` | `0ec08a0fefbd18606d9e1b7dc0ec80db829fcd9f5b002c70eb0fe2fb50494baa` |

Witness content seal, distinct from file SHA-256: **`02bedfad5f88039d78bc16be20b10afbdc2674970eecc3cf7ade651801fa7c82`**. `calibration_clock_bound_diagnosis_20261203cal02.json` retains the exact worst-certificate fields and the checked algebra above. `analysis_artifacts.sha256` records final hashes for that diagnostic, scripts, resource receipts, environment, post-analysis input checks and this report.

The reader's source-binding mechanism passed without rewriting producer pins. Selected current module hashes:

| Module in WB `tests/integration/megatron_fidelity` | SHA-256 |
| --- | --- |
| `report_late_peer.py` | `ab16065210a1c39e7bbcd38d694ac4f39790acfd9e6dd0ee08095a0bf1b1b3a4` |
| `late_peer_profile.py` | `05e9950d8fb1938c736d48186d1e72b208ad3ba6cf8135385ea4582b6d6a61ec` |
| `late_peer_rule.py` | `7ab3fa651411dd47e44a08c0e67fd3f5119d332260157cc1253a0415fec18562` |
| `cp_p2p_protocol.py` | `c0f4e974b4332ad914a522e39e79aed1c392896d4137939bf1bad90b1e79a743` |
| `late_peer_native.py` | `be7c05949c09cb84c4e4c6dd33d5e8f0d05f47acf79695f02caa109a4831d91f` |

## 7. Limits and handoff

The measured-analysis milestone self-check is `A/check_progress_20261203cal02.md`: D1–D7 CLEAR for this bounded assignment. Its correction is to stop further collection/diagnosis and deliver the current negative result, rather than reopen source closure, synthetic counterexamples or broad suites. Authoritative requirements were reread before finalization. This report leaves all lead-owned plan/progress/summary/issues/tickets and the designated independent-review file untouched.

The next action is **one independent review of this actual measured result**, using the native witness, byte-identical recompute and the retained bracket/ownership evidence. The lead owns acceptance, record updates, Git/sanitization and any later production or acquisition decision. This analysis does not prescribe another GPU run.

Still separate and unverified:

1. A supported clock ceiling and its reviewed versioned registration, if the lead can establish one without changing the accepted inequalities or substituting an observed median.
2. Policy-eligible late-peer/undisturbed/sham evidence for all four CP pairs, with admissible mixed-clock precision, disturbance isolation, sham and lane/host/post decisions. This calibration cannot serve that purpose.
3. The matched clean non-acceptance regime screen: native plus all eight replays, required forward/backward/optimizer cells, same-parent owned compute unions and the 95% rule. Calibration alone supplies none of those ratios or a serial-service qualification.
4. Separate formal operand/work/price/timing evidence for Tickets 06–08 after Ticket 05, preserving deterministic versus default-kernel boundaries. No predicted-versus-actual simulation comparison was performed here.
5. Lead-owned A/B/C integration and the other Ticket 05 bounds, including Track A's unresolved transport evidence and the joint spending decision. Nothing in this report changes the current 5/9 status or authorizes a formal store.
