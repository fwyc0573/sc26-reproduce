# Ticket 09: first Dense fit execution and read-only recovery checks

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-08 | Reopened the three published first-mode originals on the personal cloud mount. |
| 2026-12-08 | Verified replacement warmup and the real zero-GPU admission configuration. |
| 2026-12-08 | Recorded the live replacement preflight and first running observation. |
| 2026-12-08 | Recorded the stopped rank-0 attempt, corrected observer replay and unopened replacement option. |

**Result: rank 0 did not run; no fit or numerical result.** The native submission and original plan were archived verbatim at `53f1e7e`. `target_dense_fit_observation_20261208host1fit_rank0.json` contains the selected SDK observations, stop audit, evidence hashes and counterexamples. `target_dense_fit_replacement_proposal_20261208host1fitb.json` identifies the four exact proposed plans and the one additional attempt requiring authorization.

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Bound submission | One personal codesign RJob; one H800 requested; fixed image, NFS and resources match | `exp-1208-151943-327082`, UID `217ad0e9-dba9-4803-b382-edf7769f8ede`; `i-fengyicheng`, `codesign`, H800 tag, node `gpu-h800-0390.host.platform.shaipower.com`. Exact image and `100.96.128.195:/data/ycfeng:/data/ycfeng`. Memory on both live resources `125Gi` = `128000Mi` = 134217728000 bytes. | PASS, allocation only |
| Execution and release | Succeeded, exit 0, restart 0; 5 warmup and 10 measured steps in each of two modes; seven verified original digests | Job created 15:19:43 HKT; scheduled 15:19:46; local stop while Starting 15:19:49; replica finished 15:19:52. Replica `cca03184-5aa0-4026-a875-84177d911600`, `started=false`, ContainerCreating, zero restarts; no container exit code and no Running observation. No business report, 0/7 verified, empty output (marker absent). | FAIL |
| Source and spending | Release only a successful worker. Preserve exclusive attempt and count shared cloud files | All 1,766 plan source pins unchanged; `freeze_released=false`. Real `released_fit()` refused. One reservation consumed; 105 GPU-min / 840 CPU-min / 16 GiB were ceilings, not actual use. Worker running time and platform billing cannot be inferred from job lifetime. | PASS for withholding release |
| Corrected observer | Accept equivalent memory; still reject true resource mismatches; read terminal once without another stop | One read of the same Stopped UID and absent cloud marker, no signal or stop. Both representations accepted. For requests and limits separately: wrong CPU, wrong GPU, lower/higher memory, invalid memory and missing section all rejected (12/12). | PASS |
| Fresh plan option | Same input, command, policy and hardware except for marker-bearing paths; no registration or submission | Four real `prepare_plan`/`check_plan` passes, no differences after substituting the marker. Existing SDK serialized rank 0 at 0 active + 1 requested / limit 8; no blockers. All four plans require identical resources; eight Unix socket paths 76 bytes (limit 107). Fresh cloud target absent. | PASS, preflight only |

**Cause and limits.** The first observer tested the literal string `128000Mi`. Its other assertions passed on a read of the bound job. The local `rjob_stop.sh` audit at 15:19:49 HKT explicitly reports the stop, creator, Starting phase and reason. The platform object's `stopped-by` matches. Image inspection was canceled in the same second as Pod deletion; this does not establish an image defect. The launcher's later cleanup is not the initiating stop. The platform did not provide an independent manual-reason annotation. Live/historical job and replica Events were read; incident log query returned zero lines and existing DeepScan returned zero flows. Both all-operation audit queries timed out at 18 s. There was no worker `nvidia-smi` or business output; neither hardware execution nor numerical fidelity was verified.

**Repair.** The active host observer now reuses the executor’s `submit_target_dense_timing_matrix.memory_bytes`, compares each of `requests` and `limits` against `receipt['staged_budget_reservation']['resources']`, and sets terminal state immediately after checking the job identity. It checks actual quota group and H800 tag. The original and corrected scripts have independent content hashes in the evidence JSON. This change is in the host monitor; the frozen GPU execution source and native reservation were not edited. The unsuccessful original read loop was closed locally only after both job and replica were independently observed Stopped.

**Commands and environment.** Local `kun-workspace-vgen2`; HKT=UTC+8. SDK venv Python 3.10.6, brainpp 2.8.6, `STEPMIND_BACKEND=rjob`. The caller set `DENSE_CAPTURE_SSH_ROOT=i-fengyicheng@shai-ycfeng:/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112` for source readback. The verified methods below record the execution; do not rerun the consumed owner or reuse its files.

```bash
S=/data/ycfeng/tmp/phase-m-host1-4QP64ZqT
Y="$S/fit-run"
L="$S/fit-executor/launch.bash"
# Original observer at submission is archived as watch_initial.py.
# Historical owner invocation: bash "$L" "$Y/run.py" 0
bash "$L" "$Y/terminal_read.py"
timeout 60s bash "$L" /data/ycfeng/codex-home/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py exp-1208-151943-327082 --replica exp-1208-151943-327082-cfcd2084 --expected-creator i-fengyicheng --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng --start 2026-12-08T07:19:40Z --end 2026-12-08T07:20:05Z --timeout 18 --output "$Y/rca-rank0"
python3 "$Y/fix_watch.py"
bash "$L" "$Y/replay_observer.py"
bash "$L" "$Y/prepare_replacement.py"
bash "$L" "$Y/check_replacement_sdk.py"
```

The RCA collector exited 1 for the two audit timeouts; absence of audit coverage is not an empty audit result. The observer replay, rejected-release check, plan rebuilds and SDK dry run exited 0. Raw logs and selected observations remain at `$Y`. No AGY review was used for diagnosis. The all-rank simulator requires four successful reports at one marker. Existing ranks 1–3 were never registered/submitted, and the proposed replacement has no active budget. Strict, Qwen hardware and the formal matrix were not run.

The original and corrected local monitor files are `$Y/watch_initial.py` and `$Y/watch.py`. The change is also archived in `dense_fit_observer_20261208host1.patch` for review and recovery.

## Approved replacement, `20261208host1fitb`

For rank 0, `bash "$L" "$S/fit-run-b/watch.py" 0` and `bash "$L" "$S/fit-run-b/run.py" 0` used the same StepMind venv and source checkout as above. Plan `5a9f139e…`, budget `4422c423…`, 1,766 inputs, exact image, zero active + one requested / limit eight; marker and owner paths absent immediately before submission. RJob `exp-1208-170848-593968`, UID `5d109b82-4c0a-4f00-9392-74625cb6e6c7`, progressed Pending → Starting → Running at 17:09:14 HKT. Its requests and limits correctly read `125Gi`, `8`, `1`. Native business showed `on` running, `on_nvtx` not yet started. Exact start record: `target_dense_fit_start_20261208host1fitb_rank0.json`. Platform placement is verified; raw Pod inspection for worker nvidia-smi was forbidden (403). No direct device assertion or performance result is inferred from the node label. The worker, observer and conditional advancement remain attached; terminal verification uses `bash "$L" "$S/fit-run-b/verify_rank.py" RANK` after the owner and observer have both exited.

**17:16 HKT, replacement running.** Personal readback of `rank0/repetition0_rank0_on/fake.log` showed iterations 1–4 of 15 (warmup); no terminal count or device model was inferred. Before each subsequent GPU spawn the host reopens all previous reservations, latest monitoring state, live placement and command verdicts. `bash "$L" "$B/test_previous.py"` read the exact running UID and two business states, then rejected three injected changes to copies of that read: failed job, failed child despite Running platform, and restarted container. It made no platform change. The mounted CPU consumer entry is the frozen producer’s `prepare_target_dense_timing.admit` followed by both `source_paths` and `prerequisites`. `bash "$L" "$B/cpu_admission.py" preview` (SDK Python 3.10.6) serialized a single `codesign` worker: 4 CPU, zero GPU, 64000 MiB, native analysis image, local NFS and the personal cloud volume. No CPU admission, simulation sample or accuracy verdict was issued. Its independent workload timeout is 30 minutes. Exact serialized command and destination: `target_dense_fit_execution_20261208host1fitb_preparation.json`.

**Rank 0, first mode only — PASS.** `bash "$L" "$B/read_first_mode.py"` reopened the original `on` log, rank business JSON and trace from the personal mount. All three SHA-256 values matched the worker. The command exited 0 after 965.930 s (17:09:54.771–17:26:00.701 HKT); the original validator reported 15 steps, 10 measured, 160 coarse + 80 pipeline = 240 raw records, 60 pipeline receives and 15 reductions, all exactly as planned. The complete command, actual counts and digest map are in `target_dense_fit_first_mode_20261208host1fitb_rank0.json`. `on_nvtx` started in the same worker. This is a verified component of the capture, before any fit release or numerical comparison.

The optional device check in the prepared CPU worker uses `nsys export` in worker-local scratch, then joins actual kernel device IDs to the profile’s `TARGET_INFO_GPU.id`. A historical database from the same company image confirmed the schema and a real matching row; it is not device evidence for these new jobs. An attempted distinct-device scan of the older large database reached its 20-second limit; the bounded single-row schema check succeeded. The second SDK preview differs solely in the CPU worker script hash (`d27765bd9c278a96a357c135273a5581955e1a3154c29e480db4ac0eecca6b15`); GPU spending, CPU resources, image, command and destination are unchanged. The ten-sample historical admission directory retained 2,174,079 bytes; the new admission directory was absent at 17:23:50 HKT. Neither observation is a bound on these samples.
