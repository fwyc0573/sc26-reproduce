# Empirical and transport scratch cleanup report — 2026-12-05

## Modification History

| Date | Change |
| --- | --- |
| 2026-12-05 | Recorded guarded removal of completed transport and empirical-contract scratch, exact filesystem checks, released space, preserved evidence, and unchanged task gates. |

## Scope and acceptance

This report records the filesystem cleanup requested on 2026-12-05. The cleanup was limited to completed task smoke, retry, review, and historical scratch whose results had already been copied into durable task reports or retained evidence. The cleanup did not change source code, registered inputs, measurement results, thresholds, approval registries, or Git history.

Acceptance required that every selected path:

- belonged to this task and was owned by the current user;
- stayed under the fixed cleanup parents through direct-parent containment checks;
- was a non-symlink file or directory of the expected type;
- had no active process command-line reference;
- had no readable `/proc/*/fd` reference; and
- had no open-file record in the applicable `lsof` scan.

Every selected target was absent after deletion. The durable task records, source-bound provenance, formal input identities, and retained negative evidence remained present.

## Exact cleanup set

The deleted transport preparation trees were:

```text
/data/ycfeng/tmp/transport_init_review_20261203/
/data/ycfeng/tmp/transport_init_remediation_20261203/
/data/ycfeng/tmp/transport_preparation_20261203/
```

The deleted completed empirical-contract scratch was under:

```text
/data/ycfeng/tmp/empirical_price_contract_20261203/
```

Its completed attempt set was the following named direct-child group:

```text
empirical1/
empirical2/
empirical3/
empirical4/
empirical5/
empirical6/
preservation/
pytest/
resume_20261204*/
slice2_empirical/
slice2_full_resume/
slice2_peer_delay/
slice2_preservation/
slice2_probe/
slice2_probe2/
inductor/
```

The same completed empirical scratch set also included the corresponding old `.log` and `.txt` outputs and the obsolete `edit_seam.py` helper files identified by the pre-delete inventory. The four preserved direct children of the empirical root are:

```text
criterion7_failed_clock_20261205/
final_empirical/
final_preservation/
run_q.sh
```

The cleanup removed **37 exact targets** in total: the three transport trees plus the named completed empirical trees and their associated old scratch outputs. The `resume_20261204*` notation above denotes the complete set of matching completed direct-child targets selected by the pre-delete inventory; it does not select any retained final evidence.

## Guard checks and deletion result

The guard ran as a bounded filesystem operation using the current-user ownership and exact-parent checks described above. It inspected process command lines, readable `/proc/*/fd` links, and `lsof -nP +D` for the four target roots: the three transport roots and the empirical-contract root. Each `lsof` scan returned no target row with return code `1`, the no-open-file result; stderr contained only unrelated `virtiofs` and `nsfs` warnings.

Observed cleanup accounting:

| Measurement | Observed value |
| --- | ---: |
| Exact deletion targets | 37 |
| Logical bytes removed | 2,453,944,094 |
| Allocated bytes before deletion | 2,462,998,528 |
| `/data` available bytes before | 198,131,765,248 |
| `/data` available bytes after | 200,596,037,632 |
| Observed available-space increase | 2,464,272,384 |

After deletion, all selected paths were checked and absent. The difference between logical bytes, allocated bytes, and the `statvfs` available-space delta is retained as observed filesystem accounting; it is not treated as a promise about later free-space stability.

## Preserved evidence and task state

The following content was checked and retained:

- `task_memory/task_2026-11-12_megatron_trace_fidelity_migration/empirical_price_contract_2026-12-03.md`;
- CP1/CP2 native-input, operand-qualification, and wire-measurement provenance JSONs;
- the durable operand-measurement directories under
  `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp1_s4096_pp4_det/` and
  `tests/integration/megatron_fidelity/fit_preparation/dense_te_cp2_s4096_pp4_det/`;
- `/data/ycfeng/tmp/empirical_price_contract_20261203/criterion7_failed_clock_20261205/`;
- `/data/ycfeng/tmp/empirical_price_contract_20261203/final_empirical/`;
- `/data/ycfeng/tmp/empirical_price_contract_20261203/final_preservation/`; and
- `/data/ycfeng/tmp/empirical_price_contract_20261203/run_q.sh`.

No test suite was run for this step because it changed only completed filesystem scratch. The ownership, containment, process, descriptor, `lsof`, absence-after-delete, and disk-space checks directly verified the cleanup acceptance conditions.

The task state is unchanged: Ticket05 remains **7/9 verified** for Criteria 1, 2, 3, 4, 5, 7, and 8; Criterion6 remains **FAILED/open**; Criterion9 remains **TODO/open**. Ticket01 source-bound CPU readiness remains complete, while fresh native inputs/qualification, formal replay, and matched comparison remain open. `CAPTURE_RELEASES` and `BOUNDS_APPROVALS` remain empty. No GPU/RJob was submitted, no new Track A capture/control was prepared, and `origin/sc26-ae-functional` was not changed.

## Verification limits

The cleanup evidence proves the selected scratch was not referenced by the checked processes or open-file scans at deletion time. It does not prove that unrelated temporary files elsewhere on the host are task-created, and it does not remove unrelated `/data/ycfeng/tmp` content. Historical reports may continue to mention the removed validation-time paths as provenance; the cleanup report is the authoritative record that those paths are no longer retained.
