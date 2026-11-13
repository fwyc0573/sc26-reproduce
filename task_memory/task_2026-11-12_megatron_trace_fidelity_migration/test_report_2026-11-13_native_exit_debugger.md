# Native Exit Debugger Qualification

## Modification History

| Date | Change |
| --- | --- |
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
