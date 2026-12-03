# Calibration 20261202cal01: failed H800 run and source release

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-03 | Verified the authentic failed job, retained diagnostics, complete RCA query coverage and 1,845-file source release; opened I005 for CPU diagnosis. |

## Result and acceptance boundary

**FAIL — no clock measurement was released.** RJob `exp-1203-163835-999870` reached the intended H800 worker, then the calibration's CUDA runtime lookup raised `ValueError: Late peer: cannot identify the loaded CUDA runtime for calibration`. Ranks 0 and 1 retain that exception; the six other ranks later timed out retrieving NCCL initialization keys after 600,000 ms. The CUDA lookup exception is the first observed application error, not the later distributed timeout or launcher cleanup.

All eight rank reports have `execution_completed=false` and zero calibration blocks. They contain partial first-step records, not completed training or qualifying clock samples. No `profiles.json` was published. Ticket 05 remains **5/9**; Criteria 2/6/7/9 and both spending approval sets are unchanged.

The worker log immediately before the exception explicitly says `Multiple libcudart libraries found: libcudart.so.12 and libcudart.so.13`. CPU reproduction with the actual P runtime plus an existing CUDA-12 library reproduces the exact exception; Torch's dependency handle still resolves stream create/destroy/version to CUDA 13. I005's minimal repair replaces the process-wide uniqueness scan with dependency-scoped resolution. The worker's CUDA-12 absolute path/origin and full maps remain unknown. No unchanged GPU retry, timeout adjustment, runtime installation or threshold change was made.

## Identity, lifecycle and hardware

| Field | Observed value |
| --- | --- |
| RJob UID | `d8d45432-2e91-4485-a16d-fcb476f6c794` |
| Replica / UID | `exp-1203-163835-999870-cfcd2084` / `8df151e9-72df-4e92-b592-58af90c8b1d7` |
| Creator / quota | `i-fengyicheng` / `codesign`, `codesign-default`, nonpreemptible |
| Request | One replica, 8 H800, 64 CPU cores, 250 GiB |
| Actual node | `gpu-h800-0260.host.platform.shaipower.com` |
| Local NFS | `100.96.128.195:/data/ycfeng:/data/ycfeng` |
| Container imageID | `hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4` |
| Created | 2026-12-03 08:38:36 UTC |
| Replica created / container started | 10:16:51 / 10:17:01 UTC, after the CPU-quota queue wait |
| Container ended | 10:29:51 UTC, `Error`, exit 1, zero restarts |
| RJob / replica terminal | `Failed`, 10:29:52 UTC |
| Launcher cleanup | `Job Stop` logged at 10:29:53.980 UTC, **after** platform failure |
| Local owner exit | Exit 1 at 10:29:54.652080 UTC; PIDs 1868662 and 1868678 absent |
| Source release | Native receipt reports released/unchanged; independent lead recomputation confirms all **1,845/1,845** original hashes before any repair |

The frozen worker executed its `nvidia-smi` allocation check before torchrun and did not fail that check. Failure diagnostics do not preserve its complete card listing or driver version. The rank0/rank1 model readbacks independently identify NVIDIA H800, distinct UUIDs, CUDA 13.0, Torch 2.11.0+cu130, NCCL runtime 2.28.9 and Transformer Engine 2.20.2. Do not borrow the previous A node's driver or claim a preserved eight-card UUID inventory.

## Artifact authentication

Cloud directory:
`/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_s4096_pp4_det_late_peer_20261202cal01/failed_diagnostics/`

Read-only download:
`/data/ycfeng/tmp/calibration_20261202cal01_failure/failed_diagnostics/`

All **18 files** match SHA-256 values independently read from the exact cloud directory: failure metadata, native log, eight NCCL logs and eight partial rank JSONs. All 17 file entries in `failure.json` have offset 0 and `copied == original size == local size`; no retained diagnostic was truncated by its one-MiB cap. Native log size is 223,578 bytes. Raw diagnostics remain outside Git.

The untouched B native plan and submission receipt retain run `cc26b659885e5b75801a487f89239900`, marker `20261202cal01`, `registered_policy_eligible=false` and failure/release status. The submission receipt SHA-256 is `4b58dd4c6b6d0481185436264bd3c26acc23c0a3fd336a02ddb49ff5a7c93850`. Lead source-release evidence is `/data/ycfeng/tmp/calibration_20261202cal01_failure/source_release_verified.json`.

## Exact operational checks

Host: `kun-workspace-vgen2`. Platform interpreter Q: `/data/ycfeng/tmp/stepmind-env/bin/python`, Python 3.10.6, brainpp 2.8.6. All six inherited proxy variables were removed; credentials were read from the existing private directory into process memory without printing their values. All queries used personal Python clients; no local platform CLI, resubmission or manual stop was used.

1. Execute `/data/ycfeng/steptron/tests/integration/inspect_stepmind_personal_job.py exp-1203-163835-999870` with Q, `PYTHONPATH=/data/ycfeng/steptron`, `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1`, and explicit personal credential environment. Expected exact creator/source/terminal replica; actual **PASS**, Failed/exit 1, 39 log rows retained privately at `/data/ycfeng/tmp/exp-1203-163835-999870.log`.
2. Run the existing RCA collector, without creating DeepScan:

```bash
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -u -B \
  /data/ycfeng/codex-home/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py \
  exp-1203-163835-999870 \
  --replica exp-1203-163835-999870-cfcd2084 \
  --expected-creator i-fengyicheng \
  --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng \
  --start 2026-12-03T10:16:00Z --end 2026-12-03T10:31:00Z \
  --timeout 45 --output /data/ycfeng/tmp/rca-exp-1203-163835-999870
```

3. `scp -q -r -o BatchMode=yes -o ConnectTimeout=10 shai-ycfeng:/mnt/ws-jfs/ycfeng/megatron_trace_fidelity_migration_20261112/target_dense_te_cp2_s4096_pp4_det_late_peer_20261202cal01/failed_diagnostics /data/ycfeng/tmp/calibration_20261202cal01_failure/`. SSH identity was first verified as `i-fengyicheng`; all remote reads stayed inside the personal subtree. Remote `sha256sum failure.json native.log nccl.*.log` and `sha256sum samples/rank*.json` were compared using local `sha256sum -c ../cloud.sha256` and `sha256sum -c ../cloud_samples.sha256`: **18/18 PASS**.
4. Read the exact B submission receipt; recompute `sha256(Path(path).read_bytes()).hexdigest()` for every `source_sha256` entry. Require native released/unchanged flags, Failed, replica exit `[1]` and restart `[0]`. Actual **1,845/1,845 PASS**, before repair delegation; source/receipt evidence retained separately.

## RCA coverage and limits

The collector checked creator and Replica owner UID against the exact RJob. All eight query families completed successfully with complete pagination: 26 historical RJob events, zero historical Replica events, zero live events for each object, 47 RJob audit rows (1 create/46 updates), 1 Replica create audit, and zero existing DeepScan flows. Incident logs were scoped to 10:16–10:31 UTC with limit 3,000; the collected application wrapper traceback agrees with the cloud native error. Complete query bindings/timestamps and original returned event text remain in the private collector directory.

No returned event positively identifies preemption, eviction or OOM; container state reports Error/1, not OOMKilled. All returned audit `data` fields are null. No initiating manual-stop actor, reason or request time is established; these fields remain **UNKNOWN**, not the creator's identity. Queue/rjob-controller updates at 10:29:52 and the later system cleanup follow the application failure. Empty event/DeepScan results are coverage-limited negative observations, not a claim of complete node-log coverage. Sherlock node/Pod queries are unnecessary for the already-observed application exception and were not run.

## Next action

Direct agent `23880ef8-a40e-4d8` completed the minimal repair and actual CPU red/green reproduction; three targeted P regressions pass. Evidence: B's `test_report_2026-12-03_calibration_runtime_resolution.md`. Review `dffade09-5635-4f9` is bounded to this two-file change and readiness for fresh marker `20261203cal02`; the original reviewer's session retention had expired, so it could not resume. No GPU correctness is inferred from CPU symbol/lifecycle checks. Preserve the failed attempt and all earlier accepted closure evidence; do not restart broad r20/r12 review loops.
