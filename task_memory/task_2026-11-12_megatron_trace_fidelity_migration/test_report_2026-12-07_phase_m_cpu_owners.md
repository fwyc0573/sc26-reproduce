# Phase M live CPU owner verification

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-07 | Recorded exact Qwen overlap and tensor-parallel CPU owners after native release. |

## Ticket10 — overlap CPU qualification

The existing launcher73767 created `exp-1207-153626-203347`, UID `82babf76-1e3a-4cf4-8769-d7a4f9eb4481`. Personal Python API readback confirms Running, creator `i-fengyicheng`, 0GPU/16CPU/64000Mi, the pinned b7072775 image, and local NFS `100.96.128.195:/data/ycfeng:/data/ycfeng`. Replica runs on `cpu-0122.host.platform.basemind.com`, restart0. This is the original exact1858-pin plan; no duplicate submission or source edit.

## Ticket09 — TP CPU qualification

`exp-1207-133011-221429`, UID `3694cc34-3a61-434c-a2e7-ab338868b675`, remains Running/restart0 under the same personal creator, image, local NFS and0GPU/16CPU/64000Mi. Exact replica logs have advanced into `TARGET_QWEN_REDUCTION_QUALIFIED` records. Original broad-source drift and eventual wrapper verdict remain unchanged.

## Commands and result

Controller: `/data/ycfeng/tmp/stepmind-env/bin/python`, Python3.10.6/brainpp2.8.6; source the established `rjob_env.sh`, set PYTHONPATH to the consolidation integration directory plus StepTron. Call existing `inspect_job(client, exact_name, replicas=True)` and `client.logs_replica(exact_replica, tail_lines=35)` only. Exact executed source is in this session's exec record; compact readback is `phase_m_cpu_owners_20261207_1540.json`. Raw logs and complete platform readbacks remain under `/data/ycfeng/tmp/ticket10-overlap-qualification-live-20261207/`.

Expected: exact owner identity, current local mount, zero GPUs and no restart. Observed: PASS for both live-owner checks. Business completion, terminal/source release and complete operand qualification are PENDING. No predicted/actual timing comparison exists; absolute/relative errors are undefined. Formal bounds remain0/128; no MG or Phase C closure follows.
