# Target Dense Strict Fake Entry Preparation

## Modification History

| Date | Change |
| --- | --- |
| 2026-11-15 | Added the complete entry and verified CPU imports, retained-record comparisons and changed-weight refusal. |

## Change and intended gain

`tests/integration/megatron_fidelity/target_dense_fake_work.py` runs the native target entry with native fake process groups and the original native training arguments. It restores the matched NaN-check value before config construction, original initialization/RNG before step0, and original receives in place. It reuses NativeWorkAudit and its existing Dense TP1/PP2/CP1/EP1 guard. A scoped reduction recorder delegates DenseReductionReplay and still executes native fake transport/work/coalescing metadata. It retains observed identities without writing a second set of giant checkpoint/collective/pipeline tensors. Original native inputs and recorded candidate state remain separate.

The comparator reads the saved candidate JSON and compares all existing initialization, pipeline, gradient, optimizer, model, scheduler and RNG boundaries. Reading saved JSON preserves native dictionary-key serialization; comparing in-memory optimizer dictionaries would incorrectly mismatch integer keys with the native publication's string keys. Full state comparisons retain exact equality and do not use timing tolerances.

## CPU commands and expected results

```bash
python3 -B tests/integration/megatron_fidelity/target_dense_fake_work.py --help
timeout 60s bash /data/ycfeng/tmp/megatron-target-dense-fake-preflight-1115hj.sh
```

Final preflight source `/data/ycfeng/tmp/megatron-target-dense-fake-preflight-1115hj.py`; log `/data/ycfeng/tmp/megatron-target-dense-fake-preflight-1115hj.log`. Python3.12.13/Torch2.11.0+cu130/CPU host/pinned target685fb8b; no GPU allocated. Sessions76804 and67437 exit0 and are consumed. Expected CLI/AST/import and existing native audit observer construction succeed. Expected retained four CPU-native audit records compare exactly against their original publication, and a changed final model-weight identity is refused. All checks PASS; all four retained source records and the final entry hash are independently rechecked in `target_dense_fake_entry_preflight_1115hj.json`. The first passed1115hh source is retained at `/data/ycfeng/tmp/megatron-target-dense-fake-entry-source-1115hh.py`; after inspection corrected fake scope/physical-worker metadata (native fake group rank is logical, while the supported physical worker is0), then reran the affected preflight. No arithmetic or native observer guard change.

## Remaining actual verification

No initialized fake training, GPU arithmetic, complete reduction replay or GPU state is qualified by this preflight. The complete entry remains unrun. It requires the full successful target native publication and CPU original-input qualification; it refuses missing/source-mismatched prerequisites. The existing frozen DenseReductionReplay still needs the evidenced native group-occurrence pairing, MIN, singleton MAX/SUM and four-member int32 scalar SUM changes after its readers release. The native audit guard is preserved, and target Qwen remains separate. Before the actual GPU submission, prepare its exact resources/source closure and reuse already passed runtime, datasets and constructors. Timing and simulator/overlap acceptance follow actual strict state qualification.
