# Dense CPU Simulation Placement Diagnosis

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded the exact Pod creation failure and qualified the prepared zero-GPU replacement; no replacement submitted. |

## Scenario and Expected Result

The original first-repetition diagnostic uses four complete strict rank captures, ten distributed steps and zero GPUs. It should run the coarse CMD comparison, prepare CMD-only simulator inputs, and execute ten default-backend plus ten independently measured-allreduce simulations. This single repetition cannot satisfy three-repetition formal acceptance.

Original job: `exp-1114-192446-136320`; owner session87247 remains alive. Source/input manifest contains443files. No source freeze is released.

## Observations

The personal local Python API query at2026-11-14T11:33:11Z returned RJobStarting and one Pending replica with no node. Both exact RJob and replica Event queries completed successfully. They returned `StartReplicaActionFailed` at2026-11-14T11:33:04Z:

```text
Pod "exp-1114-192446-136320-cfcd2084" is invalid: spec.affinity.nodeAffinity.requiredDuringSchedulingIgnoredDuringExecution.nodeSelectorTerms[0].matchFields[0].values: Required value: must be only one value when `operator` is 'In' or 'NotIn' for node field selector
```

The original launcher places six excluded node names in one metadata.name NotIn field requirement. This is a Pod creation rejection, rather than observed queue exhaustion, image startup, workload failure or GPU measurement. No business artifact or worker log was observed. Exact evidence: `dense_original_cpu_queue_1114eb.json`; live platform/source audits: `dense_live_inspection_1114dz.json` and `dense_live_inspection_1114ea.json`.

## Prepared Correction and Verification

The new launcher retains all six node exclusions in one selector term, using six metadata.name NotIn field requirements with one value each. The worker retains the original workload and uses new unique output paths. The original files remain unchanged.

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-original-simulation-launch-1114ed.py --dry-run
```

Local personal client environment: Python3.10.6, brainpp2.8.6. The dry-run serialization and six singleton exclusion checks PASS. Requested resources remain0GPU/8CPU/32GB/codesign; source manifest443files. Raw output: `/data/ycfeng/tmp/megatron-dense-original-simulation-dry-run-1114ed.json`. Prepared scripts:

- `/data/ycfeng/tmp/megatron-dense-original-simulation-launch-1114ed.py`
- `/data/ycfeng/tmp/megatron-dense-original-simulation-worker-1114ed.py`

The dry-run does not prove actual Pod admission or business completion. Stopping the original CPU job and submitting its replacement are not yet executed. The proposal and script hashes are in `dense_original_cpu_replacement_proposal_1114ed.json`.

## Simulation and GPU Limits

Predicted step values, actual reference values and numerical errors for this diagnostic are unavailable: it did not reach business execution. There is no simulated-versus-actual PASS.

Independent API checks retain the two running GPU jobs,411corrected-capture hashes and343original-fake hashes unchanged. Corrected capture remains six singleton H800 workers; original fake remains one H800. Combined task commitment7H800 is below the approved8ceiling. The original fake now has six completed strict commands. Inspected corrected rank0/rank2 logs reached the eighth measured step, but full120sample completion and acceptance remain pending. Two corrected workers share node0042 with distinct GPU UUIDs; their actual sample distributions and host-resource effects remain to inspect.

## Subsequent Independent Capture Progress

At1114ef, every corrected worker completed its firstcommand. All60measuredranksteps satisfy strictwork;60optimizerobservations and140total recordedsubopobservations conservecomputation. The durable snapshot retains every observation and parsed childoperation in `dense_corrected_capture_first_commands_1114ef.json`. Six secondcommands remaininprogress. This is partialcapture qualification, not formalnativecompute or stepaccuracy. Stopdryrun1114ee confirms onlytheinvalidCPUjob identity; rawlog `/data/ycfeng/tmp/megatron-dense-original-simulation-stop-dry-run-1114ee.log`. Noexternalcontrol executed.
