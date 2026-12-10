# Formal Expert overlap: original state and timing jobs

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-10 | Verify all eight timed quartets and actual CPU scoring readiness. |
| 2026-12-10 | Verify placement of the eight original timed jobs and the first four released quartets. |
| 2026-12-10 | Verify strict state agreement for all eight ranks and record measured cost. |
| 2026-12-10 | Verify the first end-to-end state replay and begin the eight-rank formal run. |

[Published matrix and spending limits](test_report_2026-12-10_expert_overlap_formal_estimate.md) · [Certified original units, exact per-rank costs and readbacks](phase_m_expert_overlap_20261210_formal4_units.tar.gz). A strict readback proves agreement on initial and per-step state for the one rank; it contributes zero timing repetitions. Only the original attempt for each unit is permitted.

**First end-to-end release (rank 0): PASS.** Job `exp-1210-191402-801739`, source/matrix unchanged, node `gpu-h800-0406`. Owner, job, replica and container were checked before the production release; container exit 0, zero restarts. The personal cloud originals matched all three worker artifact hashes plus the invocation sidecar. All 15 native and replay iterations matched on the specified state (including optimizer, weights, scheduler, RNG and MoE). `pre_dp_grads` is excluded by the original acceptance policy. Container: 319 s; observed running bound 316.579 s vs 780 s cap. Four files: 24,315,040 B vs 33,554,432 B cap.

**Readback convention:** only an original `Succeeded` UID with zero local owner exit and matching business/replica identities may be signed. On rank 1 the first read refused because two listings of its directory disagreed on file count or summed bytes. After two listings and original byte identities stabilized, the same reader against the same UID passed. No new job, file repair, or relaxed check. The first refusal is retained separately from the pass.

**Commands and environment.** Under `D=/data/ycfeng/tmp/t10-r4-probe-dec10/formal-first`, submission and publication use the local personal StepMind environment (Python 3.10.6); the original worker/replay and independent evaluation use the pinned application interpreter (3.12.13). Original submission `bash "$D/launch_formal.sh" 0 strict`; independent read `python -B "$D/readback/read_unit.py" 0 strict 63e473f3-37f5-4361-a87d-3ea4ecf2481b`; formal release `bash "$D/release_checked.sh" 0 strict 63e473f3-37f5-4361-a87d-3ea4ecf2481b`. The release wrapper matches the independent cloud receipts, then invokes `release_target_dense_timing_matrix.py unit` for the same matrix digest, rank, unit and attempt 0. Remaining stricts: `python -B "$D/strict_wave.py" run`, with each node confirmed before the next request. An exclusive local owner starts each allocation once.

**Timing criteria.** The released native reference `20261210qovref2` gives a rep0 ten-step median of 667.745131068 ms (max of eight native ranks at each ordinal 5–14). Use eight released `on` rank traces for the E2E simulation; compare the ten-step medians at 10% and report every ordinal without trimming. For each rank separately compare the native and `on_nvtx` profile GPU times for total, forward, backward and optimizer, at 5% per cell; verify all ten bucket matching windows. Later repetitions require the complete rep0 assessment. The independently measured colocated diagnostic is not part of this matrix.

**All eight formal stricts: PASS.** Eight distinct job and replica UIDs; eight production certificates. Independent comparison of the original files verified six initial fields and 17 fields in each of 120 rank-steps. All eight used attempt 0; no replacement. The 32 files total 193,839,928 bytes. The first cloud reads for ranks 1 and 3 saw inconsistent directory counts/bytes. After the listings stabilized, the unchanged reader passed for the same original UIDs. Both failures and the subsequent checks are preserved. There is no elapsed-time score at this step.

| Rank | Container seconds | Seconds from observed Running | Original bytes | State ordinals |
| ---: | ---: | ---: | ---: | --- |
| 0 | 319 | 316.579 | 24,315,040 | 0–14 passed |
| 1 | 278 | 276.770 | 24,180,175 | 0–14 passed |
| 2 | 347 | 346.095 | 24,173,984 | 0–14 passed |
| 3 | 317 | 315.601 | 24,179,975 | 0–14 passed |
| 4 | 346 | 348.331 | 24,261,371 | 0–14 passed |
| 5 | 331 | 336.163 | 24,245,460 | 0–14 passed |
| 6 | 331 | 329.928 | 24,238,245 | 0–14 passed |
| 7 | 317 | 316.852 | 24,245,678 | 0–14 passed |

Exact per-rank UIDs, certificate and readback hashes and all eight signed outputs are in the linked archive. Recheck the strict-to-rep0 dependencies with `python -B "$D/rep0_wave.py" check`. The registered `after_strict.py` sequence starts one original timed quartet per rank once that check succeeds. Only those eight timed work products can supply the rep0 comparison.

**First timed wave, all eight original allocations bound.** `formal4-rep0-admissions.json` in the linked archive checks the original job and replica UIDs, matrix and budget digests, and the same-rank strict digest. For every earlier owner it records either a terminal observation or an active UID whose node was excluded. Ranks 0–7 were bound to H800 nodes 0235, 0287, 0271, 0406, 0325, 0271, 0406 and 0235 in that order. Reused nodes had finished their earlier timed work. This uses eight attempt-0 jobs; it does not require eight separate hosts over the full lifetime of the wave.

At the 20:01 HKT checkpoint, ranks 0–3 each had four successful original modes, 18 independently checked files and a production timing certificate: 16 mode runs, 72 files and 752,283,684 bytes. Container seconds by rank: 480, 433, 444, 433. For rank 0 the first independent read detected a listing/byte mismatch; two subsequent same-UID inventories recorded 18 files and 188,845,836 bytes, and the unchanged full reader then passed on the same job. The other three passed the first read. Certificates release the measurements; these four cannot produce the eight-rank elapsed estimate. Command: `python3 -B "$D/capture_rep0_admissions.py"`, followed by `python3 -B "$D/archive_unit_evidence.py"`.

**Rep0 original acquisition: 8/8 PASS (numerical scoring separate).** Eight distinct UIDs, eight successful timed owners, 32 original mode invocations, 144 retained files and 1,511,244,403 bytes; all eight production certificates and cloud readbacks matched. Running time per rank was 434.478–501.712 s from first observed Running vs the 1,020 s individual cap. Ranks 0 and 4 were read again on the same UID after exact stable catalogs; all the other timed original reads passed on their first invocation. Rank 6 demonstrates why “18 files” alone is insufficient: at 20:06:30 HKT the terminal catalog totaled 122,631,256 B; at 20:06:44 it still had 18 files but totaled the correct 189,570,850 B. The last three original readers waited for two successive complete catalogs, then all passed unchanged. The archive includes each UID, certificate hash, source readback, byte count and observed time.

`rep0_evaluation.py` returned READY, missing proofs 0 (eight strict and eight timed), with all 32 prescribed commands and original native median 667.745131068 ms. The CPU evaluation started with those exact sources, an empty output directory and no GPUs. Timing releases are now **8/24**; elapsed and compute accuracy are evaluated separately.
