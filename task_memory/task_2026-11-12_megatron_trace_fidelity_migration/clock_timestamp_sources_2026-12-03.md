# Clock timestamp guarantees and the missing independent evidence

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Bounded primary-source investigation of timestamp semantics, accuracy, clock correlation and drift; mapped findings to the current clock code without executing measurements. |

## 1. Result and applicability

**None of the inspected sources establishes a numerical GPU-to-host accuracy bound or a uniform 500 ppm residual-rate bound applicable to this acquisition's actual comparison timestamps.** They document timestamp units, conversion mechanisms, synchronization semantics and some precision descriptions. Those are not an independently justified endpoint error certificate. This is a finding about the sources inspected, not a claim that NVIDIA could never provide a more specific guarantee.

Two particularly important distinctions:

- CUPTI documents GPU-to-CPU **linear interpolation**, not an error limit for that interpolation. Its normalized timestamp API does not independently validate the GPU conversion.
- Linux really contains a **500 ppm software correction limit**, but that is not an H800 oscillator specification or an Nsight reconstruction-error bound. `CLOCK_MONOTONIC_RAW` explicitly excludes NTP correction.

Preserve the established result: all 96 certificates reproduce; the current 1000 ns requirement fails for every mixed-clock endpoint; the conditional 8,156–121,724 ns envelope is not independent precision. No arithmetic defect, new threshold, revised certificate or formal verdict is established here.

**Version boundary.** Assignment baseline: `69bb336`. Acquisition identity supplied by the task: Nsight Systems **2024.4.2.133**, H800 driver **570.124.06**, repaired Torch **CUDA 13** runtime. The inspected Nsight guide is the versioned **2024.4** guide. CUDA runtime references are **13.0.0**; PTX is **8.5**, archived with CUDA 12.6.3. The accessible versioned CUPTI references are **12.8**, displaying `v2025.1.0`; they explain that version's API, not the unverified CUPTI build inside this acquisition. A CUDA runtime version or driver version does not identify the profiler's loaded CUPTI version. Neither that identity nor the profiler's chosen timestamp callback/host clock was established by this read-only investigation. Linux v6.6 source illustrates its implementation; the worker's kernel/clocksource configuration is not asserted.

## 2. What the official sources actually say

### Export units and correlation

**[S1] Nsight Systems 2024.4, [SQLite Schema Reference](https://docs.nvidia.com/nsight-systems/2024.4/UserGuide/index.html#sqlite-schema-reference).** Both `CUPTI_ACTIVITY_KIND_KERNEL` and `CUPTI_ACTIVITY_KIND_RUNTIME` define `start`/`end` as `INTEGER`, with the comment **“Event start timestamp (ns).”** Kernel `correlationId` references the runtime correlation identifier; the runtime field is **“ID used to identify events that this function call has triggered.”**

This establishes representation units and launch/activity association. It does **not** say every nanosecond is a distinct hardware tick, quantify rounding, or promise ±1 ns accuracy. Correlation IDs identify related events; they are not a numerical clock-calibration certificate. Reading this schema documentation did not involve opening any local SQLite artifact.

**[S2] CUPTI 12.8 Activity API, [`cuptiActivityRegisterTimestampCallback`](https://docs.nvidia.com/cupti/12.8/api/group__CUPTI__ACTIVITY__API.html#group__cupti__activity__api_1gac168c4a9b5f4e9bd7553ca26118a307d).** The documented default on Linux/Android is **“clock_gettime(CLOCK_REALTIME, ..)”**, but clients may register their own timestamp callback. Crucially:

> “Timestamps for GPU activities such as kernels, memory copies and memset operations are recorded directly on the GPU.”
>
> “CUPTI performs a linear interpolation to convert GPU timestamps into CPU timestamps during post-processing.”

The same section says the callback is invoked during GPU timestamp post-processing, whereas CPU-timestamped activities invoke it at the activity itself. It warns that changing the callback mid-session can leave earlier records using the previous method.

[`cuptiGetTimestamp`](https://docs.nvidia.com/cupti/12.8/api/group__CUPTI__ACTIVITY__API.html#group__cupti__activity__api_1ga7d8294c686b5293237a6daae8eae3dde) promises:

> “Returns a timestamp normalized to correspond with the start and end timestamps reported in the CUPTI activity records. The timestamp is reported in nanoseconds.”

These are documented time-domain semantics, **not a bound on conversion error, calibration spacing, residual slope or interpolation error between samples**. The inspected sections give no such numerical bound. In particular, the default `CLOCK_REALTIME` statement must not be promoted into a claim about Nsight's actual clock selection. Likewise, a separate `cuptiGetTimestamp`/RAW comparison would examine host-domain correspondence, not independently prove the accuracy of GPU reconstruction.

### Nsight report alignment: narrower than mixed-clock accuracy

**[S1] [Time Synchronization](https://docs.nvidia.com/nsight-systems/2024.4/UserGuide/index.html#time-synchronization)** says reports from the same physical machine can use TSC values and:

> “Reports synchronized using TSC values can be aligned with nanoseconds-level precision.”

This is a documented precision description for **alignment between reports**. It neither states a numerical worst-case limit nor covers GPU timestamp reconstruction relative to a host event. The same section describes NTP errors as **“typical errors on the scale of one to tens of milliseconds”**: typical behavior, not a bound.

The [`--ts-normalize` export option](https://docs.nvidia.com/nsight-systems/2024.4/UserGuide/index.html#cli-export-command-switch-options) states that alignment accuracy is **“limited by the synchronization precision of the system clocks”** and recommends PTP or another high-precision method. `--ts-shift` applies a supplied offset. Neither option creates an accuracy guarantee. These passages cannot certify this task's RAW mapping or cross-profile isolation error merely because all records have nanosecond fields.

### CUDA duration precision and causal completion

**[S4] CUDA 13.0.0 Runtime API, [`cudaEventElapsedTime`](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html#group__CUDART__EVENT_1g40159125411db92c835edb46a0989cd6):**

> “Computes the elapsed time between two events (in milliseconds with a resolution of around 0.5 microseconds).”

The section also warns that asynchronous event recording and intervening stream operations can enlarge the measured duration. **“Around” is not a strict maximum error**, and this API returns a device-event duration, not a host-to-device offset. Same-device CUDA Event measurements cannot alone prove mixed-clock accuracy; their documented resolution cannot be copied into `host_gpu_error_ns` or into the exported-kernel timestamp allowance.

**[S5] CUDA 13.0.0 Runtime API, [`cudaStreamSynchronize`](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__STREAM.html#group__CUDART__STREAM_1g82b5784f674c17c6df64affe618bf45e):**

> “Blocks until stream has completed all operations.”

On successful completion of the correctly identified stream, this supports the causal upper endpoint used by a before-launch/after-fence host bracket. It does **not** bound how late the host resumes after device completion or promise a narrow bracket. Completion order is an actual documented semantic guarantee; a small completion-notification latency is not.

**[S6] PTX ISA 8.5, [§10.28 `%globaltimer`](https://docs.nvidia.com/cuda/archive/12.6.3/parallel-thread-execution/index.html#special-registers-globaltimer):** it is **“A predefined, 64-bit global nanosecond timer.”** The description immediately qualifies it:

> “Special registers intended for use by NVIDIA tools. The behavior is target-specific and may change or be removed in future GPUs.”

No H800-to-host accuracy or 500 ppm guarantee appears in this section. Adding a raw `%globaltimer` read would therefore not, by itself, provide the missing independently bounded host correlation.

### Linux resolution, RAW time, and the actual meaning of 500 ppm

**[S7] Linux man-pages, [`clock_gettime`/`clock_getres`, DESCRIPTION](https://man7.org/linux/man-pages/man3/clock_gettime.3.html)**; the served page identifies itself as release **5.07**, dated 2020-04-11:

> “The function clock_getres() finds the resolution (precision) of the specified clock…”

It says that `CLOCK_MONOTONIC_RAW` provides **“a raw hardware-based time that is not subject to NTP adjustments”**. Monotonic variants do not go backwards, but consecutive values may be identical. None of these statements equates resolution with error against an independent clock.

**[S8] Linux v6.6, [Timekeeping, Basic `ktime_t` interfaces](https://www.kernel.org/doc/html/v6.6/core-api/timekeeping.html#basic-ktime-t-based-interfaces):** `ktime_get_raw`/`CLOCK_MONOTONIC_RAW`:

> “runs at the same rate as the hardware clocksource without (NTP) adjustments for clock drift.”

Thus a 1 ns `clock_getres` result concerns the selected host clock's reported resolution. It does not establish either RAW oscillator accuracy or GPU timestamp accuracy. “Unadjusted” does not mean “without physical drift.”

**[S9] Linux v6.6 [`include/linux/timex.h`, lines 135–137](https://github.com/torvalds/linux/blob/v6.6/include/linux/timex.h#L135-L137)** defines:

```c
#define MAXFREQ 500000        /* max frequency error (ns/s) */
```

**[S10] Linux v6.6 [`kernel/time/ntp.c`, lines 721–724](https://github.com/torvalds/linux/blob/v6.6/kernel/time/ntp.c#L721-L724)** applies this under `ADJ_FREQUENCY`:

```c
time_freq = txc->freq * PPM_SCALE;
time_freq = min(time_freq, MAXFREQ_SCALED);
time_freq = max(time_freq, -MAXFREQ_SCALED);
```

Here 500,000 ns/s corresponds to 500 ppm. **This is a real bound on that software frequency-correction term, not a universal bound on physical clock error, total clock behavior, or relative error between two devices.** RAW bypasses that NTP correction. Even a physical GPU oscillator specification alone would not automatically bound the residual of an exported, software-correlated timestamp. The identical number does not establish the provenance or validity of this project's `DRIFT_PPM`.

**[S3] CUPTI 12.8 Usage, [§2.1 Compatibility](https://docs.nvidia.com/cupti/12.8/main/main.html#cupti-compatibility-and-requirements), [§2.2 Initialization](https://docs.nvidia.com/cupti/12.8/main/main.html#cupti-initialization), [§2.17.1 Fixed Clock Rate](https://docs.nvidia.com/cupti/12.8/main/main.html#fixed-clock-rate).** The guide explicitly permits an older CUPTI with a newer driver. Its fixed-clock advice is **“To reduce the effect of dynamic clock rates”** on performance reproducibility, not a timestamp-accuracy contract. It also warns that multiple active CUPTI clients can interfere. Neither locking SM clocks nor attaching another CUPTI subscriber is an independently justified precision remedy here.

## 3. Mapping to current code and existing observation primitives

Paths below are relative to `C=/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`; `H=tests/integration/megatron_fidelity`.

| Inspected component | What it already observes or computes | Consequence of the source findings |
| --- | --- | --- |
| `H/cp_p2p_protocol.py:35,250–278,309–324`, `ClockMap` | Intersects RAW/NVTX anchor intervals and GPU residual constraints, extending both with `DRIFT_PPM=500`. | The rate is a model premise for **both** host mapping and GPU residual propagation. The inspected documents do not validate either application. Finite consistency checks do not supply an everywhere rate guarantee. |
| Same file `:280–307`; `H/late_peer_profile.py:1209–1238`, `device_error` | Sets `gpu_resolution_ns` / same-device allowance to maximum observed marker extent plus one nanosecond. | Observed kernel duration is not a documented timestamp quantum or maximum endpoint error. No inspected export specification supplies this derivation or the assumed rounding-error bound. Keeping it conservative-looking does not make it independent hardware evidence. |
| `H/late_peer_profile.py:1457–1470`, `raw_clock` | Adds the issuer's independently read RAW observation as a permitted common translation interval. | Useful host evidence; it does not independently measure GPU conversion or establish rate between readings. |
| Same file `:1473–1520`, `measured_bounds` | Uses actual endpoint timestamps, RAW and launch/fence constraints, training/held markers, and the declared rate/allowance. | Evaluating at the correct endpoints is necessary, but does not supply the absent hardware/export premises. CUPTI normalization does not turn this conditional construction into an unconditional certificate. |
| `H/late_peer_native.py:132–246`, `CalibrationSampler` | Already has RAW reads inside NVTX ranges, RAW-before/after `_sleep(1)` plus stream synchronization, an independent nonblocking calibration stream, and interleaved training/held samples. | This is the existing causal observation mechanism to reuse. Scheduler, launch and fence-return delays contribute to bracket width; `clock_getres` does not measure those delays. More samples alone cannot certify unsampled endpoint error. |
| `H/late_peer_profile.py:1121–1190,1241–1279` | Identifies marker launch, matching successful fence, device/context/stream and correlation; retains API and RAW brackets and actual trial endpoints. | Existing ownership and causality observations are valuable and should not be replaced by a new timing framework. Valid causality is distinct from quantified clock reconstruction accuracy. |
| `H/cp_p2p_benchmark.py:251–273`; `H/regime_acquisition.py:351–445` | Other paths already reuse RAW/NVTX and synchronized marker brackets. | These are not independent new reference clocks; duplicating them does not solve the missing premise. Track A was only read, not prepared. |
| `H/context_attention_landmarks.py:95–175`; `H/replay_costs.py:191` | Existing host `perf_counter_ns` and CUDA Event elapsed landmarks. | Useful same-device/host-duration observables; neither independently certifies mixed-clock offset. No new Event instrumentation is needed merely to rediscover this distinction. |

A scoped source search found no existing direct `cuptiGetTimestamp`, timestamp-callback registration or `%globaltimer` observation primitive in the relevant project Python/CUDA/C++ sources. No standard CUDA/Nsight installation directory was present among the locally checked locations; worker headers/libraries were not accessed. This is not a claim about every installation or archived artifact.

## 4. Smallest prospective evidence route and the next decision

**Recommendation: preserve the negative result and pursue direct, independent causal evidence at the specific mixed-clock boundaries, using the existing RAW/NVTX and launch/fence mechanisms before considering any new timer.** The missing deliverable is an independently supported interval for each required host/device comparison, not another distribution of short marker durations.

The smallest prospective route is to reuse those observations to bracket the **actual compared boundaries in the same acquisition**, adding boundary-local observations only where that evidence is absent. A claim extending from a nearby marker to an unobserved endpoint still requires a justified transfer/rate bound; merely reducing marker spacing or checking a percentile does not provide one. If direct endpoint bracketing cannot preserve the required behavior or cannot resolve the comparison, it has not solved the problem. Then an applicable vendor/platform timing guarantee or a separately validated reference path is needed; another unchanged capture is not evidence of one.

This is a feasibility direction, **not** an experiment/control specification or a claim that an implementation is already qualified. It does not repair old timestamps retrospectively. It also does not propose replacing Nsight, adopting a CUPTI callback, using raw PTX clocks, changing the validation contract, removing held precision checks, or choosing a threshold.

**Concrete decision for the lead/user:** whether to authorize a bounded prospective feasibility step for endpoint-local independent evidence while preserving the current contract and refusals. If the only viable result instead remains conditional on unverified rate assumptions, accepting that result would be a separate material contract decision—not a documentation-backed correctness repair. The separate A deferral, resource decisions and all other ticket dependencies remain the lead's responsibility.

## 5. What was checked and limits

- Read current `requirements.md`, the current execution section of `plan.md`, and the requested clock/decision portions of `measurement_method_diagnosis.md`; inspected the source paths above. The retained 96-endpoint analysis was not repeated.
- Read ten substantive official pages/source files, S1–S10. Quotes were checked against fetched HTML/text or tagged kernel source. Public fetches used `curl --fail --silent --show-error --location --max-time 40`; HTML text extraction used Python **3.10.6** standard-library `HTMLParser`. Scratch copies are under `/data/ycfeng/tmp/clock_timestamp_sources_20261203/`.
- Initial guessed CUPTI 12.6.3 archive paths returned HTTP 404. The CUDA 12.6.3 documentation index links to the general CUPTI site; its version selector supplied the working 12.8 archive. After a `check-progress` self-check, further URL guessing was stopped. This preserves a visible version-applicability limitation rather than silently treating current docs as the acquisition's installed library. An initial `python` command was unavailable; `python3` was used without installing anything.
- No SQLite access, native extraction, arithmetic rerun, analyzer execution, tests, GPU/platform/cloud/authentication operation, dependency change, code/registry edit, Git write, upload or further delegation occurred. The only workspace write is this report. No universal absence of a guarantee is claimed beyond the inspected sources.
