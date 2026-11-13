# Dense Formal Controls

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Recorded command qualification, pre-submission inspection correction and active formal job. |

The corrected Dense matrix requires all four logical ranks, four modes (`off`, `on`, `nvtx`, `on_nvtx`), three independent repetitions, five warmup and ten measured steps. Every sample must preserve native local/reduced work and optimizer norms. Compute total/F/B/optimizer errors must each be at most5%; simulator step error must be at most10%. No acceptance PASS is recorded here yet.

Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-formal-launch-1113al.py`. Exact generated command/source/image/resource/environment identities are in `dense_formal_submission_1113al.json`; job `exp-1113-233310-179776`, owner65086.1H800/32CPU/256GB/codesign, fixed original company image and current local NFS. Actual node0346; container Running since15:33:54Z on November13,2026.276source/input files remain frozen.

CPU qualification: generated48captures plus24exports match the already prepared1113x commands exactly after artifact-name normalization. Window5/10/3 and allranks/modes:PASS. Generated command file `/data/ycfeng/tmp/megatron-dense-formal-commands-1113al.json`. LocalCPUinterpreter Python3.10.6; worker selects the previously qualified image interpreter `/opt/conda/envs/megatron_env/bin/python`,Python3.9.18/Torch2.1.2.

Existing input readiness `dense_existing_inputs_ready_1113ab.json` qualifies60manifests,240collectives,120DP2groups,240pipeline tensors and960previous strict comparisons.437610948720bytes of input are reused. No new capture or payload scan.

First launcher attempt:FAIL before submission because historical nativePod lookup returns404. Original `/data/ycfeng/tmp/megatron-dense-formal-launch-1113al.log`. Corrected prerequisite queries the historicalRJob phase/creator and reuses archived completion/readiness; currentjob/replica checks remain. NewGPUjobwascreated onlyonce. A transient CreateContainerConfigError/configmap-not-found state preceded Running; no business failure is inferred.

Quota inspection returned3807groupjob records despite a requestedlimit500. Freequota remainsUNKNOWN; requestedtaskGPUcount1 beforethe independentQwenjob. Currenttasktotal2H800≤8. Qwen usesrequirednodeAffinity andactualnode0162,soitdoesnotshareDense0346.

Current business/raw cloud root: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_formal_controls_1113al`. Platformsnapshot `dense_formal_live_1113al.json`; query `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-query-dense-formal-1113al.py`. Terminal status, all48captures/24exports, strict samples, predicted/actual errors and observer uncertainty remainpending.
