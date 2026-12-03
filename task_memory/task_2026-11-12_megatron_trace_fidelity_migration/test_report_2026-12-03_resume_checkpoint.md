# Resume checkpoint verification — 2026-12-03

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Independently verified restoration and acquisition identity; added accepted bounded closure, exact CPU input, normal publication and live pre-submission checks. |

## Scope and environment

Task: `task_2026-11-12_megatron_trace_fidelity_migration`, Ticket 05. Local host `kun-workspace-vgen2`, current NFS IP `100.96.128.195`. Git 2.34.1. Workload Python `/data/ycfeng/envs/megatron-core020-cu130/bin/python` 3.12.13; StepMind Python `/data/ycfeng/tmp/stepmind-env/bin/python` 3.10.6. No conda activation or dependency changes. This report verifies restoration and acquisition identity, not transport acceptance or the spending decision.

## Commands and observations

1. `git worktree list`, `git status --short` in main and A/B/C, `git remote -v`, `git ls-remote --heads origin`, and `gh repo view fwyc0573/sc26-reproduce --json nameWithOwner,url,isPrivate`.
   - Expected: exact saved heads, untouched main branch, confirmed publication target.
   - PASS: main and remote `sc26-ae-functional=f43a0510bf2468c615f53e0848041f63c1f74748`; A `02f4a1e71c926ce1d8ca6d652df600fa34a7301e`; B `54dac473b6044bcffb7594b15d92d963e72b0aee`; C `3cc09ab9e5588833c59b0a1984d20f4ffbfa13f4`. Remote `https://github.com/fwyc0573/sc26-reproduce`, `isPrivate=false`. The user explicitly authorizes direct non-force pushes to this target. Initial non-codex untracked history remains intact.
2. Python set comparison of `git diff --name-only <baseline> HEAD` against `/data/ycfeng/tmp/verify_wb_r20/candidate.paths` and `/data/ycfeng/tmp/verify_wc_r12/files206.txt`, with C's three specified task documents added.
   - PASS: B exactly 26 paths relative to `4d31ae697ef4138ebf3da22ed288c767c56b2f55`; C exactly 209 paths relative to `61310c53f5b1df3f129e677a6731c0f945e724d9`. `git diff --check` passes. Published WIP history must be preserved; adapted verification works against the same candidate bytes rather than rewriting commits.
3. `env PYTHONPATH=/data/ycfeng/steptron PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 /data/ycfeng/tmp/stepmind-env/bin/python /data/ycfeng/tmp/resume_t05_20261203/inspect_platform.py`.
   - Script clears all six proxy variables, reads personal credentials in memory without printing them, sets `STEPMIND_BACKEND=rjob`, and queries through `steptron.utils.stepmind.get_rjob_client()`.
   - PASS at `2026-12-03T07:31:24Z`: `exp-1202-170524-902198`, creator `i-fengyicheng`, `Succeeded/RJobSucceeded`, finish `2026-12-02T23:58:48Z`, `preemptible=no`, `codesign-default`; one replica with eight GPUs, 64 CPUs and 250 GiB; pinned company image digest `b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`; local NFS source `100.96.128.195:/data/ycfeng:/data/ycfeng` matches this host.
   - Correction: among 322 personal job records, one unrelated job remains Pending (`exp-1202-150811-760082`, already mentioned by the 12-02 checkpoint). No active task job was observed. No operation was performed on the unrelated job.
4. `rsync -a --ignore-existing -e 'ssh -o BatchMode=yes -o ConnectTimeout=10' shai-ycfeng:/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/t05_p2p_h800_1128f/ /data/ycfeng/tmp/t05_p2p_h800_1128f/` into a fresh local directory.
   - PASS: 31 MiB retained locally for analysis. Python `hashlib.sha256` comparison verifies all 51 inventoried files; archive `plan.json` equals Track A `t05_p2p_plan_h800_1128f.json` byte-for-byte, SHA-256 `f3bc25009f128ef5e5c37a7bcfe876df14d1559f15466aadf2ff791955c14252`. Inventory names all eight H800 cards, driver 570.124.06 and node `gpu-h800-0262`, all minimal/profile rank JSONs, 16 NCCL logs and eight Nsight/SQLite pairs.
5. Python SHA-256 recheck of every entry in the plan's `source_sha256`.
   - PASS: 70/70 source paths unchanged. Selected sanitized evidence: Track A `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/t05_p2p_platform_h800_1128f.json`.
6. `ps -p 3110078,3110086 -o pid,ppid,stat,etime,comm` and bounded reading of `/data/ycfeng/tmp/launch_h800_1128f.log`.
   - PASS for ended launcher: both PIDs absent; log records job success at 07:58:49 followed by normal launcher cleanup. User reports launcher exit 0; this session has not recovered the old shell's exit-status object independently.

## Limits and next checks

Platform success and hash integrity do not establish transport simultaneity, skew matching, lower/upper service bounds, timing accuracy or the joint spending width. At the initial checkpoint the delegates were still running. The completed closure dispositions below supersede that pending state; B/C use the user's requested local general-purpose route at actual high effort, not xhigh.

## Accepted bounded closure and exact-input checks

- **A negative result, PASS for accurate reporting / FAIL for Criterion 6:** the single xhigh review reproduced analyzer/evaluator outputs byte-for-byte (expected rc 2). Published `face20a93e885308d38732a88ef4aa2c6bc3ebe9`; the two warmup failures, 8/9 simultaneity, 7/48 probe qualification, 14/15 skew and unknown width are retained. Detailed exact commands are in A's dated test report and durable review.
- **B substantive closure, PASS with explicit historical-harness exceptions:** P 1,006 + Q 603 tests pass; authentic H800 reader checks pass on both. The original verifier remains rc 1. Same review `90d8dc62` accepted the nine semantic refusals per interpreter, full-pin positive 320/negative control and unchanged 26-file candidate; no production fix was made for message formatting. Lead used an explicit four-report staging list, `git diff --cached --check`, `git commit`, `git push origin HEAD:refs/heads/t05-late-peer` and `git ls-remote --heads origin t05-late-peer sc26-ae-functional`. Local and remote B are `25f53881b8ead418184f0a9810dae91181d2ee9f`; main remains unchanged.
- **Exact CPU inputs, PASS:** native build/readback produced identical `prepared.json` (`acbd2c06b2ae8b29595ddbaa4e721c31d28c0b901f497338ded567924131141f`). Lead copied only four absent train32 files using `sudo -n cp --no-clobber`. Initial brainpp readback raised `PermissionError` because new root-owned files retained private scratch mode 0600; root hash verification and `chmod 0644` on only those four new files resolved it. `(cd "$CACHE" && sha256sum --quiet -c "$E/exact-inputs/all.sha256")` then passed 12/12. The independent native registered-path readback validates all 32/4/4 required samples and every index row, with 16 old cache files and 1,845 source pins unchanged. Exact script/environment, all four hashes and retained failures are in B's `test_report_2026-12-03_calibration_cpu_inputs.md` and final review.
- **C Criterion 5, PASS:** same review `a18486a8` accepts genuine all-rank allocation-v1 admission: CP1 16 units <=78.93862502301843 minutes; CP2 56 units <=101.0329101965063 minutes (<105). Full r12 evidence includes 2,963 passed, 2,434 deselected, 8 failed +17 errors; all 25 non-passing entries match the exact legacy baseline after the recorded `env -u CI` legacy-only continuation. P/Q independent consumers reproduce original report bytes. 206 candidate, 13 source/test and 19 trace hashes pass. See C's Section 14 report and final review for exact commands. Lead accepted only Criterion 5, updating Ticket 05 to 5/9. These are component-based projections; actual formal 15-step elapsed values and prediction errors are not measured here.

## Live pre-submission checks and launcher limit

Executed `timeout 60s systemd-run --user --scope -p MemoryMax=30G env PYTHONPATH=/data/ycfeng/steptron PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 /data/ycfeng/tmp/stepmind-env/bin/python -B /data/ycfeng/tmp/resume_t05_20261203/inspect_calibration_admission.py`.

PASS at 08:26:08Z: authenticated personal Python read, complete 318-record listing, zero active task GPU commitments; unrelated 32-GPU Pending `exp-1202-150811-760082` untouched. Its queue receipt reported H800=10, a snapshot rather than a reservation. Local hostname/IP remains `kun-workspace-vgen2` / `100.96.128.195`.

Read-only SSH as `i-fengyicheng` confirmed the exact cloud marker absent twice; `df -Pk` reported 6,701,806,532 KiB cloud and 66,070,468 KiB local available. This is available filesystem capacity, not a measured per-job space bound or a remote worker's current scratch free-space measurement.

After B review and normal publication, started `/usr/bin/python3 -Bu /data/ycfeng/tmp/resume_t05_20261203/launch_calibration_20261202cal01.py` in a persistent local session (PID 1868662). The wrapper verifies exact plan stdout SHA-256 `a0140536c0b0c4c0d85cccace3c0b16dcee005bc6d7ad1bfaf0dddb3946f7842` and the 12-file cache manifest before executing the unchanged reviewed `submit_late_peer.py --spec .../late_peer_s4096_pp4_det.json --marker 20261202cal01 --calibration-only` through Q. Exact-input guards passed at 08:32:59Z. It retains `calibration_launcher.log`, `calibration_launcher_pid.json` and, upon exit, `calibration_launcher_exit.json` in the same private scratch directory.

Launcher start is **not** job creation, successful H800 execution, clock-v2 approval or Criterion 7 acceptance. Inspect the actual submission receipt/platform record and preserve the launcher and source freeze through release. No spending registry was changed, and no raw credentials or log dumps are included in publication.

## Post-creation queue verification and C publication

The launcher subsequently created **`exp-1203-163835-999870`** at 08:38:36Z. The runbook's `inspect_stepmind_personal_job.py exp-1203-163835-999870`, invoked with Q and personal credentials held only in process memory, verified Pending, creator `i-fengyicheng` and local NFS. A scoped `get_rjob_client().api.get_namespaced_custom_object(..., name='exp-1203-163835-999870', _request_timeout=25)` confirmed `codesign-default`, `preemptible=no`, one 8-GPU/64-CPU/250-GiB replica and the expected pinned image/source. Selected evidence is `/data/ycfeng/tmp/resume_t05_20261203/calibration_platform_created.json`.

A single ten-minute bounded read-only wait queried that exact job every 60 seconds, retaining sanitized rows in `calibration_status_wait.jsonl`. At **08:54:05Z** it remained **Pending**: CPU quota available **35 cores**, required **64**; memory was sufficient. Earlier observations reached only 63 cores. This is an external quota wait, not a failed calibration. No resource reduction, duplicate submission or operation on unrelated jobs occurred. Worker H800 identity, business outputs and terminal release are not yet verified. The persistent launcher is left alive; local-receipt watcher `6ab751b2-267a-4c8` will notify the lead on completion, launcher loss or its six-hour deadline and performs no platform/control calls.

C publication checks passed: all 206 candidate bytes still equal published `3cc09ab9`, the explicit ten-record closure list passes credential-value and private-key scans, the ticket contains five checked and four open criteria, and `git diff --cached --check` is clean. Normal commit/push produced **`a253154a8340f7b7130a199453f838dab168cb60`** on `origin/trace-fidelity-cp2-consolidation`; `git ls-remote` independently confirmed that head and unchanged main. Later queue-state documentation commits do not alter the accepted candidate.
