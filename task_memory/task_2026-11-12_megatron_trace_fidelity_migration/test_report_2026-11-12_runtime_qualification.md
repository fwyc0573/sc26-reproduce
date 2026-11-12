# Baseline Runtime Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-12 | Recorded the first probe failure, exact-job RCA coverage, and corrected probe submission. |

## Scope and Expected Results

Qualify the fixed company image and local source before training measurements. A pass requires the image-prescribed interpreter, project imports, visible H800, exact GPU GEMM, Nsight availability, matching mounted source, business report, and terminal state. This report does not establish compute or step accuracy.

## Commands and Environment

Host launcher: `/data/ycfeng/tmp/stepmind-env/bin/python` (Python 3.10.6, brainpp 2.8.6), personal `i-fengyicheng`, `STEPMIND_BACKEND=rjob`, codesign, one H800, eight CPU cores, 64 GB memory. Both submissions use the pinned company image:

```text
hub.i.basemind.com/mg-echo/megatron-h800@sha256:b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4
```

After the runbook's proxy/auth initialization, host submission command:

```bash
/data/ycfeng/tmp/stepmind-env/bin/python -u tests/integration/megatron_fidelity/submit_runtime_probe.py
```

Exact-job failure evidence command (original collector invocation):

```bash
timeout 60s /data/ycfeng/tmp/stepmind-env/bin/python -u -B \
  /data/ycfeng/stepcode-codex-home/.stepcode/codex/skills/stepmind-gpu-worker/scripts/collect_failure_evidence.py \
  exp-1112-190104-281061 --replica exp-1112-190104-281061-cfcd2084 \
  --expected-creator i-fengyicheng \
  --credential-dir /data/ycfeng/tmp/brainctl-auth-i-fengyicheng \
  --start 2026-11-12T11:01:00Z --end 2026-11-12T11:12:00Z \
  --timeout 45 --output /data/ycfeng/tmp/megatron-runtime-probe-rca-1112a
```

## First Probe — FAIL

Job `exp-1112-190104-281061`, replica suffix `cfcd2084`, node `gpu-h800-0162.host.platform.shaipower.com`. NFS source `100.96.128.195:<current worktree>:<current worktree>` and creator verified.

Selected interpreter `/opt/conda/bin/python` 3.9.18 lacked Torch, TE, apex, grouped_gemm, and pytest. CUDA toolkit 12.1.105, NSys 2024.4.2.133, NCU 2024.3.0.0, one H800 visible. No GPU GEMM or training measurement ran. NCU differs from the existing setup declaration 2024.3.2.3; NCU metrics remain unqualified.

Business marker `BASELINE_RUNTIME_PROBE_FAIL`; container started 11:05:41Z, finished 11:05:42Z with exit code 1 and `user command: exit status 1`; platform/replica Failed at 11:05:46Z. `Some critical tasks failed.` and stopTimestamp at finish time describe subsequent cleanup.

Observed cause: the new launcher selected conda base. `SC26-AE/setup-gpu.sh:16` explicitly requires `/opt/conda/envs/megatron_env/bin/python`. Commit `bfb4d6a` corrects only the selected interpreter; no image change or worker installation. The corrected probe tests this source-backed hypothesis.

Evidence: `runtime_probe.json`, `runtime_probe_first_rca.json`; raw collector directory `/data/ycfeng/tmp/megatron-runtime-probe-rca-1112a/`. Live/historical job and replica events and incident logs were readable; existing DeepScan query returned zero flows. All-operation RJob and replica audit reads each timed out after 45 seconds. Initiating manual-stop actor/reason/request time are UNKNOWN. The observed application exit establishes this failure without inferring preemption, eviction, OOM, or an external initiating stop from cleanup fields.

## Corrected Probe — PASS

Job `exp-1112-191356-660772`, replica suffix `cfcd2084`, launcher session 67531. Same resource shape, image, and local mount. Worker command now selects `/opt/conda/envs/megatron_env/bin/python` and writes distinct `runtime_probe_megatron_env.json` / `runtime_submission_megatron_env.json` outputs. Creator/NFS verified. Python3.9.18, Torch2.1.2 with CUDA12.1, TE1.3.0+5b90b7f, apex0.1, grouped_gemm0.0.1, pytest8.4.1, and current training imports succeeded. One H800 visible; GEMM exact. Business marker BASELINE_RUNTIME_PROBE_PASS; launcher final_status succeeded and exit0. Exact API/container terminal evidence is retained in runtime_megatron_env_status.json. No worker installation or image substitution was needed.

Host launch log: `/data/ycfeng/tmp/megatron-runtime-probe-megatron-env-launch.log`. Cloud report destination: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/runtime_probe_megatron_env.json`.
