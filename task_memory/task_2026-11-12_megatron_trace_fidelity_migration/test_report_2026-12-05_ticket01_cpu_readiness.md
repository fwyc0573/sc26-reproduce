# Ticket01 CPU readiness and PP4 source refresh — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Removed completed scratch after confirming no process held files open; retained the durable records and verification report. |
| 2026-12-05 | Published current-source CPU readiness for Ticket01 and six PP4 cases; independently checked all 14 records and their source hashes. |

## Result and scope

**PASS for source-bound CPU readiness only.** Ticket01 short-shape `dense_te_cp1` and all six active PP4 cases now have fresh source-bound readiness and CPU argument receipts. Every record reports `passed=true`, `execution_completed=true`, and target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` from `/data/ycfeng/tmp/megatron-target-685fb8b`.

Ticket01’s previous readiness path was stale after source changes. Its registry now uses fresh native marker `20261205cp1`, CPU operand receipt identity `20261205cp1operands`, and readiness identity `20261205cp1readiness`; the released historical timing marker `20261125cp1formal` remains unchanged. The six PP4 records are published under `screen-v5`; `screen-v4` remains untouched.

This is CPU/readiness evidence. It does not establish that the historical native operand store exists, add the missing dataloader-flag qualification to the old store, qualify native operands, replay a native trace, or authorize capture/replay on GPUs.

## Published records

| Case | Readiness record (source pins) | CPU receipt (source pins) | Readiness SHA-256 | Receipt SHA-256 |
| --- | --- | ---: | --- | --- |
| `dense_te_cp1_s4096_pp4` | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp1_s4096_pp4/screen-v5/generic_readiness.json` (1712) | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp1_s4096_pp4/screen-v5/target_dense_te_cp1_s4096_pp4_operand_cpu_20261126cp1s4096pp4operands.json` (1661) | `014815f0a98cacb680c78228f01d832b30747f94051a7948ca25f3e82ccdb1bd` | `c2d3c75810c788e82f341a43eadbbd9c8c3a57fdbbd7c0033fb40bccc4c0825b` |
| `dense_te_cp1_s4096_pp4_det` | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp1_s4096_pp4_det/screen-v5/generic_readiness.json` (1712) | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp1_s4096_pp4_det/screen-v5/target_dense_te_cp1_s4096_pp4_det_operand_cpu_20261126cp1s4096pp4detoperands.json` (1661) | `3398bc5faaf770df0ffa712b577c942c094cac8b048e2267ce30c15d8c2cbb66` | `5459ca107666959b2a4ae29954d0be03db20f9bab80a8387fab764e885de50aa` |
| `dense_te_cp1_s4096_pp4_l28` | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp1_s4096_pp4_l28/screen-v5/generic_readiness.json` (1712) | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp1_s4096_pp4_l28/screen-v5/target_dense_te_cp1_s4096_pp4_l28_operand_cpu_20261126cp1s4096pp4l28operands.json` (1661) | `a123aaea28ddf2aa2b0b6f4696d27bc351cbb6c4df9857b6f2d6a64645be3976` | `38433715c269a9f89284376931faa0df61719a3a5098bd891a90dfb32f6ba9af` |
| `dense_te_cp2_s4096_pp4` | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp2_s4096_pp4/screen-v5/generic_readiness.json` (1712) | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp2_s4096_pp4/screen-v5/target_dense_te_cp2_s4096_pp4_exchange_cpu_20261126cp2s4096pp4inputs.json` (1662) | `41ec8188fb0784bfb0bef32a82f6ebc34dbf27bac3caeac381f07e5b58e96633` | `176ded6b2ce4a094b3f26ead1f8f61770d668afc8701baa1c9bf2fc4e1d977ba` |
| `dense_te_cp2_s4096_pp4_det` | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp2_s4096_pp4_det/screen-v5/generic_readiness.json` (1712) | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp2_s4096_pp4_det/screen-v5/target_dense_te_cp2_s4096_pp4_det_exchange_cpu_20261126cp2s4096pp4detinputs.json` (1662) | `02a31e13813b241d3a2bf7a92f629e160dc0b374462b4d0f67872781c8915255` | `a5945781e5f8f538047554ad98f4ee5f85b20ebdb41cb4f9388303e107d89e84` |
| `dense_te_cp2_s4096_pp4_l28` | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp2_s4096_pp4_l28/screen-v5/generic_readiness.json` (1712) | `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp2_s4096_pp4_l28/screen-v5/target_dense_te_cp2_s4096_pp4_l28_exchange_cpu_20261126cp2s4096pp4l28inputs.json` (1662) | `61e4aeac43b4c67fd9d43522530a4698a7391bd3cba7ed3a0d73353bbeaf5caf` | `a81ccfd4dde72ab4a09845828cfaa722cee6742803a940ea693b5b5d82b180a3` |
| `dense_te_cp1` | `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp1_timing_cpu_20261205cp1readiness.json` (1712) | `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/target_dense_te_cp1_operand_cpu_20261205cp1operands.json` (1661) | `fb0a366615a9a7a222e4cce24070d05a21b454fa1f5009d478ccb3b3b09905e2` | `91b483906216bf6a2c1bbd34b51239909e0e6f004167b4b284dbb2fc57d2ade4` |

## Execution and verification

- Interpreter: `/data/ycfeng/envs/megatron-core020-cu130/bin/python`, Python `3.12.13`; CPU preparation ran with `CUDA_VISIBLE_DEVICES` empty. No GPU, StepMind RJob, or cloud-volume operation was used.
- The existing runner was `tests/integration/megatron_fidelity/prepare_target_dense_overlap_timing_cpu.py --case CASE --target-source /data/ycfeng/tmp/megatron-target-685fb8b --temporary-directory SCRATCH --fit-preparation`. For the short Ticket01 case the generated aggregate and CPU receipt are in this task directory; the PP4 runner writes into each case’s registered `screen-v5` directory. The runner’s per-probe commands and log SHA-256 values are embedded in each generic readiness JSON.
- The first CP2 PP4 attempt failed because `CUDA_DEVICE_MAX_CONNECTIONS=1` was missing. The next attempt included the required value and published a passing readiness record. One outer result collector then misread the output location after the runner exited successfully; the registered readiness files were independently reopened and validated below.
- Independent validation read 14 records: seven readiness reports with 1,712 source pins each; four CP1 CPU receipts with 1,661 pins each; and three CP2 CPU receipts with 1,662 pins each. It verified each record’s case/status/target commit and all source paths and SHA-256 values.
- Across the 14 records, 1,724 unique source paths were checked; 1,653 target assets (1,652 Python files plus `helpers_cpp.cpython-312-x86_64-linux-gnu.so`) were present and hash-matched. Result: `records_ok=True`, `bad=[]`.

The independent validation command was:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path
base = Path('tests/integration/megatron_fidelity/fit_preparation')
records = []
for directory in sorted(base.glob('*/screen-v5')):
    readiness = directory / 'generic_readiness.json'
    receipt = next(path for path in directory.glob('*.json') if path.name != 'generic_readiness.json')
    records.extend((readiness, receipt))
task = Path('task_memory/task_2026-11-12_megatron_trace_fidelity_migration')
records.extend((task / 'target_dense_te_cp1_timing_cpu_20261205cp1readiness.json',
                task / 'target_dense_te_cp1_operand_cpu_20261205cp1operands.json'))
expected = '685fb8bd970185e9ac3283fe32a5d6667bf4b268'
pins, target_assets = {}, set()
for path in records:
    data = json.loads(path.read_text())
    assert data['passed'] is True and data['execution_completed'] is True, path
    assert data['target_commit'] == expected, path
    for source, digest in data['source_sha256'].items():
        assert source not in pins or pins[source] == digest, source
        pins[source] = digest
        source_path = Path(source)
        assert source_path.is_file(), source
        assert hashlib.sha256(source_path.read_bytes()).hexdigest() == digest, source
        if source.startswith('/data/ycfeng/tmp/megatron-target-685fb8b/'):
            target_assets.add(source)
assert len(records) == 14 and len(target_assets) == 1653
print(f'records={len(records)} unique_source_paths={len(pins)} target_assets={len(target_assets)} ALL_OK=True')
PY

The original top-level shell transcripts were not retained; the per-probe argv and log digests are present in the readiness records. The first CP2 failure and successful rerun are recorded above.

## Cleanup and remaining work

After publication and consumption, seven scratch directories were removed from `/data/ycfeng/tmp`: the three `trace-fidelity-ticket01-cpu-refresh-20261205*` directories, `criterion7_refusal_20261205`, `cp2-criterion2-refresh-20261205-r2`, `cp2-criterion2-refresh-20261205-r3`, and `ticket01_cpu_preparation_20261203`. Before deletion, the host process descriptor scan found no open files under those paths. The guarded cleanup removed 1,508 files and released 352,935,936 allocated bytes (about 336.6 MiB). Durable readiness JSONs, registered case evidence, the prior preparation report, and this report remain available.

Ticket01 remains in progress. Fresh native operands, current qualification, replay, and the matched per-rank report remain outstanding. GPU capture/replay needs its separate concrete budget and explicit approval. Ticket05 remains 7/9; Criterion6 remains FAILED/open and Criterion9 remains TODO/open.
