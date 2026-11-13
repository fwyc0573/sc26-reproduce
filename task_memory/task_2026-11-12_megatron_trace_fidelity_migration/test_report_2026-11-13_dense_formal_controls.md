# Dense Formal Controls

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Recorded the first strict completed capture and prepared the existing compute/simulator continuation against the corrected formal inputs. |
| 2026-11-13 | Recorded command qualification, pre-submission inspection correction and active formal job. |

The corrected Dense matrix requires all four logical ranks, four modes (`off`, `on`, `nvtx`, `on_nvtx`), three independent repetitions, five warmup and ten measured steps. Every sample must preserve native local/reduced work and optimizer norms. Compute total/F/B/optimizer errors must each be at most5%; simulator step error must be at most10%. No acceptance PASS is recorded here yet.

Command: `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-formal-launch-1113al.py`. Exact generated command/source/image/resource/environment identities are in `dense_formal_submission_1113al.json`; job `exp-1113-233310-179776`, owner65086.1H800/32CPU/256GB/codesign, fixed original company image and current local NFS. Actual node0346; container Running since15:33:54Z on November13,2026.276source/input files remain frozen.

CPU qualification: generated48captures plus24exports match the already prepared1113x commands exactly after artifact-name normalization. Window5/10/3 and allranks/modes:PASS. Generated command file `/data/ycfeng/tmp/megatron-dense-formal-commands-1113al.json`. LocalCPUinterpreter Python3.10.6; worker selects the previously qualified image interpreter `/opt/conda/envs/megatron_env/bin/python`,Python3.9.18/Torch2.1.2.

Existing input readiness `dense_existing_inputs_ready_1113ab.json` qualifies60manifests,240collectives,120DP2groups,240pipeline tensors and960previous strict comparisons.437610948720bytes of input are reused. No new capture or payload scan.

First launcher attempt:FAIL before submission because historical nativePod lookup returns404. Original `/data/ycfeng/tmp/megatron-dense-formal-launch-1113al.log`. Corrected prerequisite queries the historicalRJob phase/creator and reuses archived completion/readiness; currentjob/replica checks remain. NewGPUjobwascreated onlyonce. A transient CreateContainerConfigError/configmap-not-found state preceded Running; no business failure is inferred.

Quota inspection returned3807groupjob records despite a requestedlimit500. Freequota remainsUNKNOWN; requestedtaskGPUcount1 beforethe independentQwenjob. Currenttasktotal2H800≤8. Qwen usesrequirednodeAffinity andactualnode0162,soitdoesnotshareDense0346.

Current business/raw cloud root: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_formal_controls_1113al`. Platformsnapshot `dense_formal_live_1113al.json`; query `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-query-dense-formal-1113al.py`. Terminal status, all48captures/24exports, strict samples, predicted/actual errors and observer uncertainty remainpending.


Formal capture checkpoint, 2026-11-14: first repetition0_rank0_off command exits0. All15 steps, strict native operands and optimizer norms qualify. Ten measured wall samples include replay I/O: median72110.912098ms, range69044.008713–82658.994693ms. These wall observations cannot be used directly as compute or observer-perturbation measurements. Remaining47captures/24exports and actual source/owner terminal remain pending; the unique oneH800 job and276-file freeze continue.

Prepared CPU analysis route: `/data/ycfeng/tmp/megatron-dense-formal-analysis-launch-1114a.py` reuses the existing native/fake compute analyzer, active-trace projection and90per-sample simulator comparisons. Dry-run `bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-formal-analysis-launch-1114a.py --dry-run > /data/ycfeng/tmp/megatron-dense-formal-analysis-dry-run-1114a.json`: PASS; Python3.9AST and binding to corrected capture1113al plus qualified native scoped1113b controls/compute:PASS. This launcher is prepared only, not started; no new job or analysis result is claimed. Before its zeroGPU workers execute, it requires the actual Dense terminalSucceeded/unchangedhashes, all72commands exit0, all48captures and complete strictwork. It preserves raw on/on_nvtx modes separately and independently schedules active traces. Predicted compute/step errors remain pending; original5%/10%bounds hold.

Analysis outputs will be `dense_formal_compute_1114a.json`, `dense_formal_simulation_inputs_1114a.json`, and `dense_formal_step_comparison_1114a.json`. Cloud simulation destination `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_formal_simulation_1114a`. CPU simulation uses the previously qualified `/data/ycfeng/envs/miles-agent-opd-cpu/bin/python`, existing schedule directory and H800_SXM hardware; preserved metrics and archived logs will settle the actual error and observer limits.
