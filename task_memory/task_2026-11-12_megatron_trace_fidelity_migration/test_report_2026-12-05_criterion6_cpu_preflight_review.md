# Criterion6 CPU preflight review — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Compared both CPU preflight outputs, rechecked all source pins and reconciled the candidate schedule with the benchmark loop. |

## Result and scope

**PASS for local preflight identity only; Criterion6 remains FAILED/open.** The Python3.10 and Python3.12 JSON outputs are byte-identical, all75 recorded source pins match the current local files, and neither a plan nor a submission receipt exists at the registered paths. This audit did not contact StepMind or submit a job.

The preflight describes a candidate shape of eight H800 GPUs, 64 CPUs, 256 GiB memory and `codesign`, using the pinned H800 image digest `b7072775e8a4dd7bd21ef5efe73b398875923968274ef001fa807985d9e101e4`. Its cloud directory is only a candidate path. The schedule generator produces675 registered waves per mode; the benchmark also performs30 initialization waves per mode, for **1,410 wave loops** across `minimal` and `profile`.

No credible worker runtime upper bound or measured output-storage use is recorded. The old RJob creation-to-completion span includes queueing and cannot serve as a worker runtime bound. Consequently, this artifact is not a submission-ready time/storage budget. The earlier `h800_1128f` result remains negative: two warmups incomplete, simultaneity8/9 cells (one at6/10), probe/sham qualification7/48, and matched skew14/15 (one at5/10). The extrapolated0.39ms value remains unmeasured.

## Inputs and exact checks

- Preflight artifacts: `/data/ycfeng/tmp/criterion6_cpu_preflight_20261205/py310.json` and `py312.json`.
- Interpreter for this audit: system `python3`, Python3.10.6.
- Local audit: compare raw JSON bytes and SHA-256; load `source_sha256`; require every path to exist and match its digest; check `plan_path` and `receipt_path`.

The exact audit command was:

```bash
python3 - <<'PY'
import hashlib, json
from pathlib import Path
base = Path('/data/ycfeng/tmp/criterion6_cpu_preflight_20261205')
a, b = (base / 'py310.json'), (base / 'py312.json')
raw_a, raw_b = a.read_bytes(), b.read_bytes()
assert raw_a == raw_b
assert hashlib.sha256(raw_a).hexdigest() == '30a7bb635c5acc0f88bb7c5ddcbec65e8e56b9d18453a502b7644df67b1934bd'
data = json.loads(raw_a)
assert all(Path(path).is_file() and hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
           for path, digest in data['source_sha256'].items())
assert not Path(data['plan_path']).exists()
assert not Path(data['receipt_path']).exists()
print('byte_identical=True source_pins=75 missing=0 changed=0 plan_exists=False receipt_exists=False')
PY
```

**Observed:** both files have SHA-256 `30a7bb635c5acc0f88bb7c5ddcbec65e8e56b9d18453a502b7644df67b1934bd`;75/75 source pins match; plan and receipt are absent. PASS for preflight integrity.

## Decision and limits

Criterion6 acceptance still requires a qualified 32 MiB transport measurement on the actual topology, with all four stage pairs posting simultaneously, and an analysis of its effect on peer release and the critical path. This local audit supplies neither that measurement nor a justified runtime/storage cap. Keep the production approval registry empty and do not submit a GPU job until a concrete input/resource/time/storage proposal is approved. Criterion9 remains TODO/open.
