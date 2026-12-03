# Verification: complete-path transport initialization

## Modification History

| UTC date | Change |
| --- | --- |
| 2026-12-03 | Recorded executor and independent-review evidence, restored the omitted token assertion, and verified the narrow remediation. |

## Scope and outcome

**CPU/CODE READY.** The original wave body now executes30 fixed initialization waves before the original baseline and675 registered waves per mode. The single independent review found no producer defect and one P2 test omission. The lead restored the expected persisted token for every active initialization and registered row, calculated from the wave ID and actual receive/source direction.

This is not Criterion6 acceptance, a physical-clock certificate, evidence of improved H800 measurements, or GPU permission. The original acquisition negatives, polling budgets, thresholds, ready marker, Work/consumer identities and wave denominators remain unchanged.

Paths under `/data/ycfeng/sc26-reproduce/.worktrees/trace-fidelity-cp2-consolidation`:

- Producer: `tests/integration/megatron_fidelity/cp_p2p_benchmark.py`.
- Regression: `tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_worker_rendezvous_and_consumer_order`.
- Executor evidence: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/transport_preparation_2026-12-03.md`.
- Independent review: `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/review_transport_preparation_2026-12-03.md`, agent351cbcc8-19d3-496, actual configured thinking high.

## Checks and actual results

| Check | Expected | Actual | Result |
| --- | --- | --- | --- |
| Executor source regression plus polling/Gloo neighbors | Preserve bootstrap/affinity/baseline and old body; complete initialization precedes registered observations |73 passed in7.75s; executor log `/data/ycfeng/tmp/transport_preparation_20261203/final.log` | PASS |
| Independent pre-remediation direct cases | All64 rank/stratum/readiness cases execute both modes |64 passed in3.59s | PASS |
| Independent pre-remediation token fault | Corrupt persisted tokens must fail |1 passed in0.98s despite `token=[]` | FAIL; genuine omitted assertion |
| Lead post-remediation direct cases | Preserve both phases' correct tokens and previous invariants |64 passed in3.65s, exit0 | PASS |
| Lead in-memory token fault | Fail specifically at the restored token equality |1 failed in1.09s, pytest exit1, at test line3216 with `[] != [1,5012,10023,15034,20045,25056]`; fault-check wrapper exit0 | PASS |

The fault was injected into one Python process; repository producer bytes were not mutated. The earlier nine unchanged neighbor cases were not rerun after an assertion-only edit. No broad suite, analyzer, SQLite extraction, GPU, cloud, package installation or environment activation was performed.

## Exact lead command and environment

Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python3.12.13. Existing Torch runtime2.11.0+cu130; CUDA devices hidden for these CPU tests. Existing environment setup was read and sourced; no conda activation or dependencies were installed.

```bash
source /data/ycfeng/tmp/transport_preparation_20261203/env.sh
export S=/data/ycfeng/tmp/transport_init_remediation_20261203
mkdir -p "$S"/{tmp,cache,mpl,torch,triton,inductor}
export TMPDIR="$S/tmp" XDG_CACHE_HOME="$S/cache" MPLCONFIGDIR="$S/mpl"
export TORCH_HOME="$S/torch" TRITON_CACHE_DIR="$S/triton" TORCHINDUCTOR_CACHE_DIR="$S/inductor"
cd "$S"
"$P" -B -m pytest -c /dev/null -p no:cacheprovider --rootdir="$S" \
  --basetemp="$S/tmp/green" \
  "$C/tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_worker_rendezvous_and_consumer_order" \
  -q > "$S/green.log" 2>&1
"$P" -B - > "$S/mutation.log" 2>&1 <<'PY'
import os
from pathlib import Path
import pytest
import cp_p2p_benchmark as worker
path = Path(worker.__file__)
source = path.read_text()
assert source.count('token=actual,') == 1
exec(compile(source.replace('token=actual,', 'token=[],'), str(path), 'exec'), worker.__dict__)
code = pytest.main(['-c', '/dev/null', '-p', 'no:cacheprovider',
                   '--rootdir=' + os.environ['S'],
                   '--basetemp=' + os.environ['S'] + '/tmp/mutation',
                   os.environ['C'] + '/tests/unit_tests/profiler/test_cp_p2p_benchmark.py::test_worker_rendezvous_and_consumer_order[True-0-one_pair_one_dir]', '-q'])
print('Injected-fault pytest exit:', code)
assert code == 1, code
PY
```

`env.sh` sets `C`, `P`, `H`, the frozen target checkout and `PYTHONPATH` in this order: frozen target, integration helpers, `megatron-sim-engine`, repository root. It also sets `PYTHONNOUSERSITE=1`, `PYTHONDONTWRITEBYTECODE=1`, `CUDA_VISIBLE_DEVICES=''`, `SIMULATOR_HARDWARE_TYPE=H800_SXM` and `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`. The lead inspected the actual log's failure location rather than treating the expected exit alone as evidence.

## Resource proposal and limitations

The retained scheduled windows total9.323134513s; the measured between-mode transition is88.849102504s. A225-wave subset saves an estimated6.215423009s of scheduled body time but requires a new schedule/reader contract. The reviewed recommendation is therefore one changed full acquisition, using fixed initialization and the existing complete runner/reader. Proposed ceiling:8 H800,15 minutes from worker start, maximum2 GPU-hours. This is not a measured end-to-end estimate, and setup/export durations are not independently established. No such allocation is approved or submitted. Fresh plan/source/input preflight and a concrete user budget decision remain required.
