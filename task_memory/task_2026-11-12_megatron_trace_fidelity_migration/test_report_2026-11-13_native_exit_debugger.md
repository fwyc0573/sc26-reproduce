# Native Exit Debugger Qualification

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-13 | Verified debugger exit propagation in the company image, including a two-rank torchrun abort. |
| 2026-11-13 | Prepared a mounted debugger and verified exact inferior exit propagation on the CPU host. |

## Purpose and Recorded Hypothesis

The native Qwen reference `exp-1113-162740-083100` aborted at process teardown after third-repetition publication with `double free or corruption (fasttop)` onrank2. The native corrupting component remainsUNKNOWN. The company image has nogdb, and the observedCPUworker's core_pattern points toapport. Thus repeat native execution should first gain an actual native stack capture; another ordinary retry would not distinguish the faulting components. A debugger is an explicitly perturbed diagnostic, not an unperturbed timing reference. It must retain a nonzero result onabort; no `_exit` or suppressed failure is allowed.

CPUhost preparation command: `python3 /data/ycfeng/tmp/megatron-prepare-native-debugger-1113c.py`. Copied installed GDB12.1, its actualldd dependencies, CPython3.10standard library andgdbsupport files into `/data/ycfeng/envs/megatron-native-gdb-12.1/`;840files/120630030bytes. Existing interpreter/training environments are untouched. The debugger uses its ownloader `--library-path`; `PYTHONHOME` initializes only its embedded interpreter and is explicitly removed from the inferior environment before execution. Preparedbinary/loader hashes and selected validation: `native_gdb_host_preflight_1113c.json`.

ExactCPUhost check:

```bash
timeout 60s python3 tests/integration/megatron_fidelity/probe_native_gdb.py --runtime /data/ycfeng/envs/megatron-native-gdb-12.1 --output /data/ycfeng/tmp/megatron-native-gdb-host-probe-1113c.json
```

Python3.10.6. Expected/actual normalexit0/0, explicitnonzero7/7, SIGABRTdebugger255/255 withactualSIGABRTandnative`#0`stack. **PASS3/3**. The debugger's255 is its signal-stop outcome and is not claimed to be the inferior's normal exitcode. Fullcommand/logs remain in the exacttemporaryreport. Source passesPython3.9AST anddiffchecks.

The nextzero-GPU company-image check must run the same probe against thatimage's selected CPython3.9.18, including realptrace/loader/library behavior. GPU diagnosis remains conditional on thatcheck; noGPU allocated to wait for preparation. Formalnativeoff reference, native faulting component andthree successfulrepetitions remainunqualified.

## Company-Image CPU Submission

Prepared actual launcher `/data/ycfeng/tmp/megatron-native-gdb-image-launch-1113c.py`,0GPU/2CPU/8GB/codesign/companyimage andcurrentlocalparentNFS `100.96.128.195:/data/ycfeng:/data/ycfeng` so the preparedruntime andsource are bothavailable. FirstCPU dry-run caught a newline escapingSyntaxError in itsinlineartifact writerbeforeanysubmission; replaced itwith astructuredmultilinePythonstring andactualPython3.9AST/SDK dry-runPASS. Source/inferiorcodeunchanged.

`exp-1113-181416-868927` completed with platform/replica **Succeeded**, worker exit0/restart0 on node0256. The company image's Python3.9.18 passed all three checks: normal0, explicit7, and SIGABRT debugger255 with an actual stack. Creator, company image, current-local parent NFS and four source/runtime hashes were verified before the owner ended. Selected evidence: `native_gdb_image_probe_1113c.json` and `native_gdb_image_submission_1113c.json`.

## Distributed Exit Propagation

Exact CPU-only launcher: `/data/ycfeng/tmp/megatron-native-gdb-distributed-launch-1113c.py`; 0GPU/2CPU/8GB/codesign, same company image and local parent NFS. Its worker executed `tests/integration/megatron_fidelity/probe_native_gdb_distributed.py` through the image's Python3.9.18/Torch2.1.2. The exact two torchrun command vectors are retained in `native_gdb_distributed_probe_1113c.json`.

`exp-1113-182739-179859` completed with platform/replica **Succeeded**, worker exit0/restart0 on node0104. Expected/actual: two normal ranks produce torchrun0/0; rank1 SIGABRT produces torchrun1/1 and an actual rank1 SIGABRT/#0 stack. **PASS2/2**. Creator, company image, parent NFS and all six source/runtime hashes passed; owner ended normally. Receipt: `native_gdb_distributed_submission_1113c.json`. This establishes failure propagation for this actual launcher, without CUDA initialization or any timing claim.

`native_gdb_rank.py` saves each rank's debugger output to the personal cloud and returns the debugger's failure. `run_qwen_native_exit_diagnostic.py` reuses the unchanged native command builder and inserts that wrapper into torchrun. CPU dry-run on Python3.10.6 passes three expert-replicas repetitions, eight ranks, eight microbatches and the accepted5/10 window; Python3.9 AST passes for all three diagnostic scripts. Exact command output: `/data/ycfeng/tmp/megatron-native-exit-dry-1113d.json`. No training teardown, library or native exit behavior is changed.

The debugger preparation is complete. The next GPU execution tests the recorded native teardown hypothesis by capturing the actual failing native call stack. GDB perturbs execution, so its samples cannot satisfy formal timing acceptance. The original reference remains Failed and its corrupting component remains UNKNOWN until incident evidence identifies it. The next eight-GPU diagnostic waits for the current eight-GPU pipeline audit to terminate; no additional B allocation is made meanwhile.


## Actual Native Diagnostic Outcome

Eight-H800 diagnostic `exp-1113-185210-797611` completed with platform/replica **Succeeded**, container exit0/restart0. Creator, company image and current-local parent NFS match; all21 source/runtime hashes are unchanged. Receipt: `old_qwen_native_exit_diagnostic_submission_1113d.json`; actual three command results: `old_qwen_native_exit_diagnostic_1113d.json`.

All three expert-replicas repetitions returned0. Read all24 per-rank GDB logs and sample files using `/data/ycfeng/tmp/megatron-qwen-native-exit-samples-read-1113d.py` through bounded personal SSH, then reused actual `summarize_ranks` on the host. Expected/actual:24 normal native exits, no SIGABRT/SIGSEGV,360 complete rank-steps, each8F/8B/one finite successful optimizer. **PASS** for completed diagnostic execution. Exact sample/log hashes and paths: `native_exit_diagnostic_qualification_1113d.json`.

**The original abort was not reproduced and its corrupting component remains UNKNOWN.** No failing stack was obtained, no teardown or library code was changed, and the original native off reference remains Failed. The normal GDB run cannot establish a repair or unperturbed timing acceptance. Its third repetition is not substituted for the failed formal third repetition.

The next unchanged, no-GDB native controls fill the required two-case successful reference coverage. Exact CPU-prepared launcher `/data/ycfeng/tmp/megatron-qwen-native-off-launch-1113e.py`; six actual command vectors, two cases xthree repetitions, accepted5/10 windows and8microbatches pass dry-run/AST/SDK checks. Same8H800/64CPU/256GB, image, native source and15 frozen files. Submission is conditional on the GDB job's Succeeded containers and owner receipt, and any new abort remains a real failed run. This measures the required reference; it does not assume the intermittent failure disappeared.
