# Dense matched native timing: preparation and resource decision

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Recorded the independent milestone review outcome. |
| 2026-12-08 | Verified the six native controls, terminal resources and three CPU profile exports. |
| 2026-12-08 | Recorded the bounded decision, live admission and actual Running owner. |
| 2026-12-08 | Reopened native prerequisites, isolated accounting, verified the new host source and actual SDK template. |

Ticket 09. Original release `phase-m-dense-fit-release` at `66fd064`, native timing executor `phase-m-dense-matched-native` at `8cfdf40`. `N=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT/dense-matched-native`; `A=$N/final`. SDK: personal StepMind Python 3.10, H800/codesign; unit probes used `/data/ycfeng/envs/megatron-core020-cu130/bin/python` (3.12.13). Durable outputs: `validation_2026-12-08_phase_m/20261208host1matched_preparation.json`, the `target_dense_native_timing_*20261208host1matched.json` plans, and `target_dense_native_timing_20261208host1matched_proposal.json`.

| Check | Expected and observed |
| --- | --- |
| Input preparation | Authoritative `prepare_plan` on the mounted zero-GPU worker (`$N/{cpu,worker}.py`): 4 CPU, 64000 MiB, 15 container seconds, no restarts, successful owner and replica `exp-1208-213801-319904`. Four original fit captures (28 files) and 10 simulator outputs verified. This one CPU job was never resubmitted. Local host without cloud mount was insufficient for the simulator digests. |
| GPU receipts | Frozen executor's dry-run refused the two ancillary event-sample reports in each of two checkouts. Actual single-GPU terminal receipt kept. `$N/check-receipts.py` passed the original three published files; changed UID, creator, GPU descr., reservation and business digest, unknown role and malformed terminal receipt all refused. Existing matrix accounting selection: 14 passed. Two elapsed watchdog tests passed, including a replacement UID at the cap; the budget owner does not stop it. |
| Source binding | `bash "$A/env.bash" "$A/bind.py"`: rechecked all 1,782 original pins and added 50 from the actual new host and outer worker import closure. All counterpart source bytes matched except the two accounting/monitor files. The six training commands, worker recipe, image, case, configuration, paths and 5+10/3 protocol stayed identical. The final change from reviewed candidate `ee589bdb…` to `4475a810…` is only the elapsed-cap same-UID check. The running four-mode executor was not edited. |
| SDK and cloud | `bash "$A/env.bash" "$A/mount.py"` serialized the real SDK up to controller interception: 1 active + 4 requested / 8, no blockers, 1 replica / 4 H800 / 32 CPU / 256000 MiB, correct group, NFS and cloud mount, no job created. `bash "$A/env.bash" "$A/check-inputs.py"` reopened all 38 cloud originals from the personal mount. Four local destinations and the exclusive cloud directory were vacant. |
| Spending basis | Old six-window run: 215 container seconds, 44 files, 1,464,701,705 bytes; largest of three profiles 32,521,511 bytes. These are old measurements, not upper bounds for the new release. Proposed independent attempt 0: 45 observed Running minutes, 180 GPU-minutes, 1440 CPU-core-minutes, 4 GiB including every output. No replacement or formal accuracy claim. |

CPU checks: `python -B -m pytest --noconftest -q tests/unit_tests/profiler/test_target_dense_timing_matrix.py -k 'receipt_accounting or worktree_gpu_inventory or nine_gpus_refused or unbound_task_job or absent_jobs_count or malformed_receipt'`; `python -B -m pytest --noconftest -q tests/unit_tests/profiler/test_target_timing_budget.py -k 'watchdog or replacement_uid'`. Formal compute and simulated step errors remain unmeasured.

`bash "$A/env.bash" "$A/decision.py"` reopened all 1,832 pins. AGY exited 124 after 540 seconds, stderr `error: interrupted`, no stdout or verdict, no retry. The executor recorded the decision under standing authorization. `bash "$A/env.bash" "$A/register.py"`, `bash "$A/start.bash"`: attempt 1 rejected; lock admission 1+4/8, no blockers. `exp-1208-220100-730966` UID `49e8d510-bb75-480b-8472-418a417879c6` Running at 2026-12-08T14:01:13.993902+00:00 on `gpu-h800-0072.host.platform.shaipower.com`, personal creator and source mount matched. Verification uses `bash "$A/after.bash"`. No numerical conclusion at start.

## Terminal measurement and independent readback

PASS for native controls only. Owner `exp-1208-220100-730966`, UID `49e8d510-bb75-480b-8472-418a417879c6`, `gpu-h800-0072`, one replica on four distinct H800s; job/replica Succeeded, owner and container exit 0, restarts 0, all 1,832 source digests unchanged. Scheduled 22:01:06, container 22:01:10 to 22:06:28 HKT: 322 s scheduled to finish, 318 s container (21.2 GPU-min and 169.6 CPU-core-min), 317.406 s from first observed Running through owner completion. All were below the approved 45-minute observation cap. These clocks do not measure an invoice.

`$A/verify.py`, `$A/reopen.py` and `$A/profiles.bash` with `$A/profile.py`; see `$A/{verify,independent-stat,reopen,profiles}.log`. The first cloud read returned the five-window intermediate control. At 22:07:35 HKT the cloud copy matched the final six-window host digest `cd2facdb3b1a11517e73132d9e417283f4410a8dd988196dd30097019a74be39`. The last platform poll saw 163,607,440 bytes; the independently reopened directory contained 244,384,113 bytes in 58 files, below 4 GiB: 24 rank JSON, 24 one-byte text placeholders, six logs, three profiles and the business record. Text placeholders do not establish device activity. The retained inventory records every digest and path.

Six windows × four ranks × 15 steps = 360 rank-steps, including 240 measured rank-steps. All 60 corresponding-rank maxima recalculated from originals matched. Median distributed step time by repetition, in ms: off [399.312, 391.737, 390.248]; NVTX [623.105, 635.304, 617.192]. These are separate perturbation conditions. Pinned Nsight 2025.5.2.266 exports and the existing native attribution reader qualified 40/40 measured samples in each profile, 120/120 overall, zero orphan correlations. `target_dense_native_timing_20261208host1matched_attribution.json` contains each original profile identity, SQLite digest and per-rank/per-step phase times. No predicted values, absolute/relative errors, 5% or 10% verdict, or conservative fake elapsed bounds were produced.

The independent read-only success review used the matched plan, terminal submission, business, verified control, inventory and Ticket 09. `$A/success.{prompt,md,err,exit}`: timeout at 420 s, exit 124, zero stdout, `error: interrupted`. No AGY verdict and no resubmission. The 60 maxima and 120 native samples above are executor checks.
