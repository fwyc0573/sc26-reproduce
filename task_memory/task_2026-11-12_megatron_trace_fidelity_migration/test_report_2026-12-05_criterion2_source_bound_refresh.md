# Criterion2 source-bound readiness refresh — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Corrected the later scratch-path state: r2/r3 were validation-time scratch and were removed after the r7 consumers finished; durable source-bound records remain. |
| 2026-12-05 | Refreshed all six PP4 long-case readiness and CPU receipt manifests against the fixed target commit; independently verified every recorded source hash. |

## Result and scope

This refresh republishes the CPU admission inputs that the Criterion2 target-first harness must consume. The six cases are:

- `dense_te_cp1_s4096_pp4`
- `dense_te_cp1_s4096_pp4_l28`
- `dense_te_cp2_s4096_pp4`
- `dense_te_cp2_s4096_pp4_l28`
- `dense_te_cp1_s4096_pp4_det`
- `dense_te_cp2_s4096_pp4_det`

All records bind the fixed Megatron-Core target commit `685fb8bd970185e9ac3283fe32a5d6667bf4b268` and target source `/data/ycfeng/tmp/megatron-target-685fb8b`. Every record has `passed=true`.

The refreshed manifests contain the following source-pin counts:

| Case group | Generic readiness | CPU receipt |
| --- | ---: | ---: |
| `dense_te_cp1_s4096_pp4` | 1712 | 1661 |
| `dense_te_cp1_s4096_pp4_l28` | 1712 | 1661 |
| `dense_te_cp1_s4096_pp4_det` | 1712 | 1661 |
| `dense_te_cp2_s4096_pp4` | 1712 | 1662 |
| `dense_te_cp2_s4096_pp4_l28` | 1712 | 1662 |
| `dense_te_cp2_s4096_pp4_det` | 1712 | 1662 |

Each manifest pins `megatron/profiler/cp_primitives.py` to SHA-256
`68f6c5aad23f4dd4bcdfcaff6fd15ae9ec656d7a315cfdd413aba9a053eab80b`. The source-manifest generator now includes this module alongside `core020_capture.py` and `cmd.py`, so the extracted CP replay seam remains auditable by every consumer.

The refresh also carries four contract corrections needed by the current target-first path:

- the empty readiness fixture uses `tmp_path` rather than the active task evidence;
- the native-audit refusal assertion follows the current error wording;
- CP2 empirical fixtures select `EMPIRICAL_FORMAT` and `EMPIRICAL_BASIS` when the target has an empirical acceptance contract;
- the schema-2 policy fixture supplies `replay_resources(..., include_mounts=False)`.

## Independent source validation

Command:

```bash
/data/ycfeng/envs/megatron-core020-cu130/bin/python \
  /data/ycfeng/tmp/cp2-criterion2-refresh-20261205-r3/validate_source_refresh.py
```

The validator read all 12 JSON records, checked `passed`, target commit, source existence and every SHA-256 value, and specifically checked the CP primitive pin. Observed output:

```text
records=12
unique_source_paths=1722
cases:
  dense_te_cp1_s4096_pp4: generic=1712, cpu=1661
  dense_te_cp1_s4096_pp4_det: generic=1712, cpu=1661
  dense_te_cp1_s4096_pp4_l28: generic=1712, cpu=1661
  dense_te_cp2_s4096_pp4: generic=1712, cpu=1662
  dense_te_cp2_s4096_pp4_det: generic=1712, cpu=1662
  dense_te_cp2_s4096_pp4_l28: generic=1712, cpu=1662
target_commit=685fb8bd970185e9ac3283fe32a5d6667bf4b268
cp_primitives_sha256=68f6c5aad23f4dd4bcdfcaff6fd15ae9ec656d7a315cfdd413aba9a053eab80b
ALL_OK=True
```

At validation time, the script and log were stored at `/data/ycfeng/tmp/cp2-criterion2-refresh-20261205-r3/`, with earlier evidence at `/data/ycfeng/tmp/cp2-criterion2-refresh-20261205-r2/`. The r2/r3 scratch directories were later removed after the r7 consumers finished; the 12 source-bound records and this report remain. See `test_report_2026-12-05_task_index_cleanup.md` for the cleanup evidence.

## Relation to the target-first harness

The focused target-first native I/O/replay suite already passed `31 tests in 9.05s`. The earlier complete target-first comparison remains `553 passed / 11 failed / 17 errors / 117 warnings` on the current branch and `548 passed / 15 failed / 17 errors / 1 skipped / 118 warnings` in the read-only baseline. Those results were classified as stale source-bound fixtures, historical path-dependent inputs and stale contracts, with no demonstrated CP seam regression.

This refresh supplies the current source-bound readiness and CPU receipts for the six long cases. It has not yet been consumed by a new complete-harness rerun, so Criterion2 remains open until every required deterministic path reads these refreshed, source-readable, contract-compatible inputs and the remaining failures are classified.

## Verification limits

- This report is CPU/source validation and harness preparation evidence only.
- It does not provide an H800 transport price, native timing, compute or step accuracy, physical clock certificate, spending approval or GPU allocation.
- `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain empty.
- No GPU/RJob was started for this refresh.
