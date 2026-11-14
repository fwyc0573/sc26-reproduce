# Native Dense CMD Measurement Prerequisite

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-14 | Qualified native CMD-on capture on CPU before the four-H800 measurement. |

The existing real-distributed controls now retain the existing CMD event spans and sub-operations. `--modes on` selects CMD timing without Nsight. Defaults remain the existing off/NVTX controls. This enables a matched coarse forward/backward/optimizer comparison; an elapsed native span that includes communication must not be reported as pure compute.

Commands:

```bash
PYTHONPATH=tests/integration/megatron_fidelity /data/ycfeng/envs/miles-agent-opd-cpu/bin/python -m pytest -q tests/unit_tests/profiler/test_cmd_trace_controls.py tests/unit_tests/profiler/test_native_compute_scopes.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-native-cmd-cpu-launch-1114au.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-ended-owner-check-1114ay.py
```

Local result: 35 checks PASS in 2.06s, three prepared repetitions each use 5 warmup and 10 measured steps, Python 3.9 grammar PASS. Company CPU job `exp-1114-164342-392117`, owner 52613 exit0, Succeeded/container exit0/restart0. Worker Python 3.9.18, Torch 2.1.2; the compiled dataset helper and actual capture module import passed. `dense_native_cmd_cpu_1114au.json` retains the exact prepared commands. Independent personal API verification confirms creator, pinned company image, local NFS and 41 unchanged source hashes; the reader has ended.

Expected GPU outputs: three complete repetitions, four ranks each, 15 successful finite-update steps each, measured sample CMD counts 4 forward/4 backward/1 optimizer. All rank/sample elapsed values must be retained. Native compute acceptance, observer perturbation and step comparison remain pending.

Actual native CMD-on measurement1114av completed `exp-1114-165227-862671`, fourH800/32CPU/256GB, creator i-fengyicheng, pinned company image and current localNFS. Owner58586exit0, Succeeded/containerexit0/restart0; independent `ended_owner_verification_1114ba.json` releases275 unchanged hashes before subsequent core edits. Node0175; initial platform Events show company-image pull before workload start, not a workload failure. WorkerPython3.9.18/Torch2.1.2. Three repetitions each execute15successful finite-update steps on allfour ranks;120measured ranksteps retained. Raw cloud path: `/mnt/codesign-exp/ycfeng/megatron_trace_fidelity_migration_20261112/dense_native_cmd_1114av/`.

Commands:

```bash
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-dense-native-cmd-launch-1114av.py
bash /data/ycfeng/tmp/megatron-personal-run.sh /data/ycfeng/tmp/megatron-ended-owner-check-1114ba.py
PYTHONPATH=tests/integration/megatron_fidelity python3 tests/integration/megatron_fidelity/compare_dense_native_cmd.py --native-controls task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_native_cmd_1114av.json --fake-compute /data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-qwen-output-shapes/task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_formal_compute_1114a.json --compute-relative-tolerance 0.05 --output task_memory/task_2026-11-12_megatron_trace_fidelity_migration/dense_native_fake_cmd_1114ba.json
python3 /data/ycfeng/tmp/megatron-dense-native-cmd-integrity-1114bd.py
```

Native step medians:326.858127024/316.197865177/313.752650283ms. Earlier nativeoff medians:302.472950891/304.567497224/297.405431047ms. These are independently executed windows on different nodes; the inter-run differences alone do not isolate CMD overhead from scheduling variation. Keep the original nativeoff as the unperturbed step reference.

Matched coarse event spans compare120native ranksteps with240fake ranksteps (CMD-only and CMD+NVTX, each3repetitions x4ranks x10samples). Independent duration/arithmetic verification PASS for every recorded operation; all samples and both modes are retained. `dense_native_fake_cmd_1114ba.json` contains each phase/op value and absolute/relative errors. `dense_native_cmd_integrity_1114bd.json` independently forms F/B/optimizer sums per complete sample before medians. Values below are CMD-only per-run medians; each cell is fake/native milliseconds and relative error.

| Repetition | Rank | Forward | Backward | Optimizer |
| --- | ---: | --- | --- | --- |
| 0 | 0 | 62.975/64.780; 2.786% | 61.995/65.270; 5.018% | 86.680/86.890; 0.242% |
| 0 | 1 | 62.810/64.935; 3.273% | 62.280/66.455; 6.282% | 86.585/86.915; 0.380% |
| 0 | 2 | 64.980/65.935; 1.448% | 83.435/63.910; 30.551% | 86.775/86.885; 0.127% |
| 0 | 3 | 65.750/72.025; 8.712% | 60.015/63.595; 5.629% | 86.860/86.910; 0.058% |
| 1 | 0 | 64.170/63.145; 1.623% | 63.225/64.920; 2.611% | 86.720/86.845; 0.144% |
| 1 | 1 | 64.095/62.165; 3.105% | 62.665/67.040; 6.526% | 86.585/86.780; 0.225% |
| 1 | 2 | 65.650/66.020; 0.560% | 60.365/62.455; 3.346% | 86.930/86.825; 0.121% |
| 1 | 3 | 63.700/65.215; 2.323% | 59.090/64.710; 8.685% | 86.780/86.680; 0.115% |
| 2 | 0 | 63.975/63.560; 0.653% | 63.125/64.105; 1.529% | 86.725/86.895; 0.196% |
| 2 | 1 | 63.030/64.235; 1.876% | 62.745/65.130; 3.662% | 86.755/86.840; 0.098% |
| 2 | 2 | 64.000/64.675; 1.044% | 59.055/62.535; 5.565% | 86.935/86.760; 0.202% |
| 2 | 3 | 63.230/63.745; 0.808% | 58.800/61.950; 5.085% | 86.810/86.810; 0.000% |

Forward/backward/optimizer maximum median errors are8.712253%/30.550775%/0.379681%. Backward also differs by5–9% on multiple other ranks/repetitions. Thus the current coarse-span comparison does not pass5%. The first repetition rank2 spike remains in the results. No sample removal, ordinary-gap deduction, scaling or threshold relaxation is applied.

Native DP CMD medians46.395–48.395ms contain local finalization, collective cost and arrival waits, whereas fake DP CMD medians4.800–4.820ms contain local work and recorded communication. Native embedding CMD spans2.770–2.805ms on ranks0/1 and19.365–21.080ms on ranks2/3 contain different arrival waits; the corresponding fake communication-only CMD is0ms. They are separate communication records, not evidence of missing fake F/B computation. The independent communication benchmark remains the backend-cost evidence; these arrival-inclusive spans must not replace it.

Native optimizer includes scalar all-reduces observed in the earlier complete native profiles, but no scalar communication sub-operations appear in this CMD capture. Therefore subtracting only named DP/embedding CMDs cannot produce a fully qualified pure-compute total. Same-capture native command spans/sub-operations are retained; remaining coarse backward differences are UNKNOWN without matching native/fake launch/stream evidence at those exact samples. Prior GPU-active comparisons remain a separate observation and cannot cancel a coarse-span failure. NativeCMD/fakeNVTX spans are affected by profiler perturbation. Formal compute, overlap, migration and B/A remain pending.

Independent integrity:120native measured ranksteps/240fake ranksteps/1560per-operation duration/error checks PASS. Its initial checker incorrectly required CMD records during the five warmup steps; actual timing correctly starts at trace-start6. The checker now validates full work counts on every step and timed CMD counts only in the measured window. No capture value changed. CMD-only F+B+optimizer elapsed-sum medians fail5% on first repetition rank1(6.369413%) and rank2(9.339644%); other median sums range0.195462–4.450332%. Component failures remain independent and cannot be canceled by those sums. Maximum individual sum error63.885441%, retained.
